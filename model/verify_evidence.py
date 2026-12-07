"""Run an experimental adapter locally against a source and two proposed quotes."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm.utils import load

from model.evidence_attention import MemoryBudget, choices, encode_evidence


def main(args):
    config=json.loads(args.config.read_text())
    memory=MemoryBudget(config)
    model,tokenizer=load(str(args.model),adapter_path=str(args.adapter),trust_remote_code=False)
    source=args.source.read_text()
    options=[item.read_text().strip() for item in args.options]
    if not all(options) or options[0]==options[1]:
        raise ValueError("Provide two distinct quote candidates")
    ids=encode_evidence(tokenizer,source,options)
    if len(ids)>config["max_sequence_tokens"]:
        raise ValueError("Use a smaller excerpt that fits the calibrated experiment")
    symbols=("А","Б")
    option_ids=mx.array([tokenizer.encode(item,add_special_tokens=False)[0] for item in symbols])
    scores=choices(model,mx.array([ids]),mx.array([len(ids)-1]),option_ids)[0]
    probabilities=mx.softmax(scores)
    chosen=mx.argmax(probabilities).item()
    position=source.find(options[chosen])
    result={
        "choice":symbols[chosen],
        "model_probabilities":dict(zip(symbols,probabilities.tolist())),
        "exact_match_verified":position>=0,
        "citation":{"start":position,"end":position+len(options[chosen]),"text":options[chosen]} if position>=0 else None,
        "memory":memory.check(),
    }
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("model","adapter","config","source"):
        cli.add_argument(name,type=Path)
    cli.add_argument("options",nargs=2,type=Path)
    main(cli.parse_args())
