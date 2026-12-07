"""Measure D1 token budgets and parameter budgets for planned adapter comparisons."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from tokenizers import Tokenizer


REGIONS = {"tail8":(56,64),"tail16":(48,64),"middle16_31":(16,32),"middle32_47":(32,48),
           "middle_plus_tail":((32,48),(56,64)),"all64":(0,64)}


def indices(region):
    bounds=REGIONS[region]
    if isinstance(bounds[0],int):
        return list(range(*bounds))
    return [layer for start,end in bounds for layer in range(start,end)]


def parameter_totals(config, region, rank):
    text=config["text_config"]
    hidden=text["hidden_size"]
    intermediate=text["intermediate_size"]
    linear_qkv=2*text["linear_num_key_heads"]*text["linear_key_head_dim"]+text["linear_num_value_heads"]*text["linear_value_head_dim"]
    linear_z=text["linear_num_value_heads"]*text["linear_value_head_dim"]
    q=text["num_attention_heads"]*text["head_dim"]*(2 if text.get("attn_output_gate") else 1)
    v=text["num_key_value_heads"]*text["head_dim"]
    selected=indices(region)
    modes=Counter(text["layer_types"][i] for i in selected)
    attention=(modes["linear_attention"]*(2*hidden+linear_qkv+linear_z)
               +modes["full_attention"]*(2*hidden+q+v))*rank
    feedforward=len(selected)*2*(hidden+intermediate)*rank
    return {"layer_count":len(selected),"attention_qv_or_gdn_qkv_z":attention,
            "ffn_up_down":feedforward,"attention_plus_ffn":attention+feedforward}


def run(args):
    config=json.loads((args.model/"config.json").read_text())
    tok=Tokenizer.from_file(str(args.model/"tokenizer.json"))

    def count(value):
        return len(tok.encode(value,add_special_tokens=False).ids)

    tokens={}
    for mode in ("s1","s2","s3","s5"):
        row_count=input_count=loss_count=0
        with (args.inputs/f"train-{mode}.jsonl").open() as stream:
            for line in stream:
                row=json.loads(line)
                row_count+=1
                if mode=="s1":
                    input_count+=count(row["text"])
                    loss_count+=max(0,count(row["text"])-1)
                else:
                    prompt=count(row["document"])+count(row["question"])
                    if mode=="s2":
                        lengths=[count(row["answer"])+1]
                    elif mode=="s3":
                        lengths=[count(row[key])+1 for key in ("chosen","rejected")]
                    else:
                        lengths=[count(row["label"])+1]
                        prompt+=count(row["claim"])
                    loss_count+=sum(lengths)
                    input_count+=sum(lengths)+prompt*len(lengths)
        batch=args.microbatch*args.accumulation
        tokens[mode]={"records":row_count,"text_token_count_without_chat_markup":input_count,
                      "target_token_positions_per_epoch":loss_count,
                      "updates_if_all_records_once_per_epoch":math.ceil(row_count/batch)*args.epochs}
    report={"run_status":"budget only; legal baseline qualification precedes training",
            "microbatch":args.microbatch,"gradient_accumulation":args.accumulation,
            "epochs_for_budget_comparison":args.epochs,"data":tokens,
            "matched_target_position_budget":min(row["target_token_positions_per_epoch"] for row in tokens.values()),
            "s5_open_and_verifier_positions_per_epoch":sum(tokens[task]["target_token_positions_per_epoch"]
                                                          for task in ("s2","s5")),
            "configurations":{region:{str(rank):parameter_totals(config,region,rank) for rank in (1,4,8,16)}
                              for region in REGIONS},
            "notes":["Equal target positions are not equal device time. S3 processes both completions.",
                     "Use the same archived source families and evaluate on an independently frozen open set.",
                     "S4 needs an independently qualified teacher source. Expert routing needs diverse confirmed domains."]}
    args.report.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for arg in ("model","inputs","report"):
        cli.add_argument(arg,type=Path)
    cli.add_argument("--microbatch",type=int,default=1)
    cli.add_argument("--accumulation",type=int,default=4)
    cli.add_argument("--epochs",type=int,default=3)
    args=cli.parse_args()
    if min(args.microbatch,args.accumulation,args.epochs)<1:
        cli.error("Batch, accumulation, and epochs must be positive")
    run(args)
