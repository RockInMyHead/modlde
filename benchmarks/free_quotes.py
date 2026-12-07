"""Small open-generation transfer check for a completed evidence adapter."""
import argparse
import gc
import json
from pathlib import Path
import re
from time import monotonic

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load

from model.evidence_attention import MemoryBudget

CJK=re.compile(r"[\u3400-\u9fff\U00020000-\U0002fa1f]")


def run_arm(weights, adapter, rows, memory):
    model, tokenizer = load(str(weights),adapter_path=str(adapter) if adapter else None,trust_remote_code=False)
    mx.eval(model.parameters())
    output=[]
    for row in rows:
        words=row["quote"].split()
        cue=" ".join(words[:min(6,max(2,len(words)//3))])
        turns=[
            {"role":"system","content":"Ты юридический помощник. Отвечай по-русски по данному источнику."},
            {"role":"user","content":f"Источник:\n{row['context']}\n\n"
             f"Скопируй дословно текст пункта, который начинается со слов «{cue}». Ответь только цитатой."},
        ]
        prompt=tokenizer.apply_chat_template(turns,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        start=monotonic()
        text="".join(event.text for event in stream_generate(
            model,tokenizer,prompt,max_tokens=164,sampler=make_sampler(temp=0),prefill_step_size=128,
        )).strip()
        output.append({"document_id":row["document_id"],"answer":text,"exact_quote":row["quote"] in text,
                       "chinese_characters":bool(CJK.search(text)),"seconds":round(monotonic()-start,3)})
        memory.check()
    del model,tokenizer
    gc.collect()
    mx.clear_cache()
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("model","adapter","data","config","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    settings=json.loads(args.config.read_text())
    rows=[]
    for line in args.data.read_text().splitlines():
        row=json.loads(line)
        if row["label"]==0:
            rows.append(row)
        if len(rows)==12:
            break
    if len(rows)!=12:
        raise ValueError("Need twelve frozen test cases")
    guard=MemoryBudget(settings)
    result={name:run_arm(args.model,adapter,rows,guard)
            for name,adapter in (("base",None),("adapted",args.adapter))}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    for arm,values in result.items():
        print(json.dumps({"arm":arm,"n":len(values),"exact":sum(r["exact_quote"] for r in values),
                          "chinese_answers":sum(r["chinese_characters"] for r in values)},ensure_ascii=False))
