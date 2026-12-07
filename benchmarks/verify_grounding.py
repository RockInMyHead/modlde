"""Audit whether selecting between fixed options actually depends on the source."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import random

import mlx.core as mx
from mlx_lm.utils import load

from model.evidence_attention import MemoryBudget, batches, choices, read_split


def changed_source(row):
    lines=row["context"].splitlines(keepends=True)
    flipped=[]
    found=False
    for line in lines:
        if line.strip()==row["quote"]:
            start=len(line)-len(line.lstrip())
            stop=start+len(row["quote"])
            flipped.append(line[:start]+row["altered"]+line[stop:])
            found=True
        else:
            flipped.append(line)
    if not found:
        raise ValueError(f"No exact paragraph to swap for {row['document_id']}")
    return {**row, "context":"".join(flipped), "label":1-row["label"], "context_switched":True}


def orientation(quote, alternate):
    matcher=SequenceMatcher(None,quote,alternate,autojunk=False)
    units=[(quote[a:b],alternate[c:d]) for tag,a,b,c,d in matcher.get_opcodes() if tag!="equal"]
    left=tuple(a for a,_ in units)
    right=tuple(b for _,b in units)
    return tuple(sorted([left,right])),left


def shortcut(train,test):
    prior=defaultdict(Counter)
    for row in train:
        key,version=orientation(row["quote"],row["altered"])
        prior[key][version]+=1
    matches=0
    for row in test:
        first=row["options"][0]
        if first==row["quote"]:
            key,version=orientation(row["quote"],row["altered"])
        else:
            key,version=orientation(row["altered"],row["quote"])
        second=next(part for part in key if part!=version)
        prediction=int(prior[key][second]>prior[key][version])
        matches+=prediction==row["label"]
    return matches/len(test)


def bootstrap(base,adapted,seed):
    values=[int(adapted[key])-int(base[key]) for key in base]
    rng=random.Random(seed)
    mean=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(4000))
    return [mean[100],mean[3899]]


def test(rows, model_path, adapter, batch_size, guard):
    model, tokenizer=load(str(model_path),adapter_path=str(adapter) if adapter else None,trust_remote_code=False)
    model.eval()
    mx.eval(model.parameters())
    ids=mx.array([tokenizer.encode(option,add_special_tokens=False)[0] for option in ("А","Б")])
    output={}
    for step,(batch,inputs,last,labels) in enumerate(batches(rows,batch_size,tokenizer.eos_token_id)):
        scores=choices(model,inputs,last,ids)
        picked=mx.argmax(scores,axis=-1).tolist()
        for (row,_),prediction,expected in zip(batch,picked,labels.tolist(),strict=True):
            group=output.setdefault(row["document_id"],{})
            key=f"{'switched' if row.get('context_switched') else 'original'}_{expected}"
            group[key]={"prediction":prediction,"label":expected}
        if step%8==0:
            guard.check()
        if step%50==0:
            print(json.dumps({"arm":"adapted" if adapter else "base","batch":step},ensure_ascii=False),flush=True)
    del model,tokenizer
    mx.clear_cache()
    strict={}
    correct=0
    for identity,group in output.items():
        assert len(group)==4
        checks=[row["prediction"]==row["label"] for row in group.values()]
        correct+=sum(checks)
        strict[identity]=all(checks)
    return {"all_four_correct":sum(strict.values())/len(strict),"per_choice_accuracy":correct/(4*len(strict)),
            "families":len(strict),"choices":4*len(strict)},strict,output


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("model","adapter","data","config","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--batch-size", type=int, default=8, choices=(2,4,8))
    args=cli.parse_args()
    settings=json.loads(args.config.read_text())
    memory=MemoryBudget(settings)
    original=[json.loads(line) for line in (args.data/"test.jsonl").read_text().splitlines()]
    training=[json.loads(line) for line in (args.data/"train.jsonl").read_text().splitlines()]
    amended=[changed_source(row) for row in original]
    work=args.output.with_suffix(".jsonl")
    with work.open("x") as stream:
        for record in [*original,*amended]:
            stream.write(json.dumps(record,ensure_ascii=False)+"\n")
    # Use the same tokenization and prompt as the original test.
    from mlx_lm.utils import load_tokenizer
    tok=load_tokenizer(args.model,{"trust_remote_code":False})
    batches_input=read_split(work.parent,work.stem,tok,settings["max_sequence_tokens"])
    arms={}
    verdicts={}
    raw={}
    for arm,adapter in (("base",None),("adapted",args.adapter)):
        arms[arm],verdicts[arm],raw[arm]=test(batches_input,args.model,adapter,args.batch_size,memory)
    result={"shortcut_original_accuracy":shortcut(training,original),
            "strict_accuracy_delta_95_ci":bootstrap(verdicts["base"],verdicts["adapted"],settings["seed"]),
            "arms":arms,"predictions":raw,"memory":memory.check()}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({key:value for key,value in result.items() if key!="predictions"},ensure_ascii=False))
