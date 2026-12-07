"""Full-vocabulary greedy A/B on the 27B, loading one decoder block at a time."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_unflatten

from model.stream27 import open_checkpoint, StudioBudget, load_tokenizer, log, new_cache, step
from model.train27 import attach, prompt_tokens, records, snapshot


def run(args):
    started=monotonic()
    config=json.loads(args.config.read_text())
    guard=StudioBudget(config["peak_mib"],config["max_swap_growth_mib"])
    c=open_checkpoint(args.model)
    adapter_result=json.loads((args.adapter/"result.json").read_text())
    assert c.fingerprint==adapter_result["actual_base"]["configuration_and_index_sha256"]
    adapter_path=args.adapter/"adapters.safetensors"
    assert hashlib.sha256(adapter_path.read_bytes()).hexdigest()==adapter_result["checkpoint_sha256"]
    tok=load_tokenizer(c.root,{"trust_remote_code":False})
    chosen=[]
    pending=set(args.case_id or args.categories)
    for row in records(args.test):
        key=row["id"] if args.case_id else row["category"]
        if key in pending:
            chosen.append(row)
            pending.remove(key)
    if pending or not 1<=len(chosen)<=3 or args.max_tokens<1:
        raise ValueError(f"Need one to three test cases and a positive token limit: {pending}")
    norm,head=c.norm_and_head()
    prefix="language_model.model.layers.63."
    trained=tree_unflatten([(k.removeprefix(prefix),a) for k,a in mx.load(str(adapter_path)).items()])
    arms=[]
    for row in chosen:
        prompt=prompt_tokens(tok,row)
        for tag in ("base","adapted"):
            arms.append({"id":row["id"],"category":row["category"],"arm":tag,"prompt":prompt,"out":[],
                         "cache":[new_cache(i) for i in range(64)],"done":False,
                         "quote":row["quote"],"gold":row["target"],"first_token_seconds":None})
    log(phase="setup",cases=[r["id"] for r in chosen],checkpoint=c.fingerprint,memory=guard.check("generate_setup",health=True))
    for position in range(args.max_tokens):
        live=[arm for arm in arms if not arm["done"]]
        if not live:
            break
        hidden=[c.embedding(arm["prompt"] if position==0 else [arm["out"][-1]]) for arm in live]
        for index in range(64):
            block=c.block(index)
            if index==63:
                attach(block,config["lora"])
                base=tree_unflatten(list(snapshot(block).items()))
            following=[]
            for arm,x in zip(live,hidden,strict=True):
                if index==63:
                    block.update(trained if arm["arm"]=="adapted" else base)
                cache=arm["cache"][index]
                h=step(block,x,cache)
                mx.eval(h,cache.state)
                following.append(h)
            hidden=following
            del block
            mx.clear_cache()
            if index%8==0 or index==63:
                guard.check("generation_layers",health=index==63)
        for arm,x in zip(live,hidden,strict=True):
            token=mx.argmax(head(norm(x[:,-1]))[0]).item()
            if position==0:
                arm["first_token_seconds"]=round(monotonic()-started,3)
            arm["done"]=token in tok.eos_token_ids
            if not arm["done"]:
                arm["out"].append(token)
        log(phase="decode",step=position+1,active=sum(not a["done"] for a in arms),
            prefixes=[{"id":a["id"],"arm":a["arm"],"text":tok.decode(a["out"])} for a in arms],
            seconds=round(monotonic()-started,2),memory=guard.check("decode"))
    results=[]
    for arm in arms:
        answer=tok.decode(arm["out"])
        results.append({k:arm[k] for k in ("category","id","arm","gold","first_token_seconds")}
                       | {"answer":answer,"output_tokens":len(arm["out"]),"exact_quote":arm["quote"] in answer,
                          "finish":"eos" if arm["done"] else "length"})
    payload={"mode":"offline, streamed native greedy generation over the complete vocabulary",
             "maximum_generated_tokens":args.max_tokens,"results":results,
             "seconds":round(monotonic()-started,3),"memory":guard.check("decode_done",health=True)}
    args.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    log(phase="complete",**payload)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("model","adapter","test","config","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--categories",nargs="+",default=["analysis","insufficiency"])
    cli.add_argument("--case-id",action="append",default=[])
    cli.add_argument("--max-tokens",type=int,default=16)
    run(cli.parse_args())
