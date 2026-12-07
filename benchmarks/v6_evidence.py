"""Freeze independently labelled claims from completed native generations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from benchmarks.v4_evidence_data import CLASSES


def freeze(args):
    # Loading these metrics does not execute inference.
    from benchmarks.v5_evidence_trace import select_claims

    groups, key = {}, {}
    for generation_path, source_path in args.origin:
        generation=json.loads(generation_path.read_text())
        source={x["prefix"]:x for x in json.loads(source_path.read_text())["cases"]}
        if generation.get("state")!="complete" or generation["identity"]["holdout_sha256"]!=sha256(source_path.read_bytes()).hexdigest():
            raise ValueError("Claims require a completed answer with its pinned context")
        for reply in generation["responses"]:
            case=source[reply["case"]]
            group=groups.setdefault(reply["case"],{"question":case["question"],"document":case["document"],"claims":{}})
            for offset,claim in select_claims(reply["answer"],args.per_arm):
                if reply["answer"][slice(*offset)].strip()!=claim:
                    raise ValueError("A claim is not a literal part of the actual response")
                if claim in group["claims"].values():
                    continue
                name=f"claim-{len(key)+1:03}"
                group["claims"][name]=claim
                key[name]={"case":reply["case"],"arm":reply["arm"],"span":list(offset),
                           "generation_sha256":sha256(generation_path.read_bytes()).hexdigest(),
                           "source_sha256":case["source_sha256"]}
    rng=random.Random(28649)
    for group in groups.values():
        entries=list(group["claims"].items())
        rng.shuffle(entries)
        group["claims"]=dict(entries)
    args.packet.write_text(json.dumps({"classes":CLASSES,"cases":groups},ensure_ascii=False,indent=2)+"\n")
    args.key.write_text(json.dumps(key,indent=2)+"\n")


def evaluate(args):
    import mlx.core as mx
    from benchmarks.v4_decode import StageReader
    from model.evidence_v3 import EvidenceHead
    from model.evidence_v4 import encoded, metrics
    from model.prefix_v6 import ShardedPrefix
    from model.stream27 import load_tokenizer, open_checkpoint, step
    from model.stream_engine import HostBudget, atomic_json

    cases=json.loads(args.packet.read_text())["cases"]
    labels=json.loads(args.labels.read_text())
    key=json.loads(args.key.read_text())
    rows=[]
    for group,item in cases.items():
        for name,claim in item["claims"].items():
            if name not in labels:
                raise ValueError("A frozen claim has no independent verdict")
            truth=labels[name]
            if truth["label"] not in CLASSES or not truth["reason"] or key[name]["case"]!=group:
                raise ValueError("Invalid independent claim qualification")
            rows.append({"id":name,"question":item["question"],"document":item["document"],"claim":claim,"label":truth["label"]})
    args.output.mkdir(parents=True,exist_ok=True)
    checkpoint=open_checkpoint(args.model)
    try:
        guard=HostBudget(args.output)
        tokenizer=load_tokenizer(checkpoint.root,{"trust_remote_code":False})
        rows=encoded(tokenizer,rows)
        store=ShardedPrefix(args.output/"prefix",rows,checkpoint.fingerprint)
        store.build(checkpoint,StageReader(checkpoint,args.cache,0),guard)
        native=checkpoint.block(63)
        features=[]
        for i in range(len(rows)):
            h=step(native,store.read(i))[0,-1].astype(mx.float32)
            x=mx.fast.rms_norm(h,None,1e-6)
            mx.eval(x)
            features.append(x)
        features=mx.stack(features)
        expected=mx.array([CLASSES.index(r["label"]) for r in rows])
        metadata=json.loads((args.heads/"result.json").read_text())
        out={}
        for mode,width in (("linear",0),("mlp",16)):
            weights=args.heads/(mode+".safetensors")
            info=metadata["heads"][mode]
            if sha256(weights.read_bytes()).hexdigest()!=info["weights_sha256"]:
                raise ValueError("Evidence checkpoint changed")
            head=EvidenceHead(features.shape[-1],width)
            head.load_weights(str(weights))
            logits=head(features)
            out[mode]={"calibrated":metrics(logits,expected,info["temperature"]),"raw":metrics(logits,expected),
                       "probabilities":dict(zip((r["id"] for r in rows),mx.softmax(logits/info["temperature"],axis=-1).tolist(),strict=True))}
        atomic_json(args.output/"qualification.json",{"source_families":len(cases),"claims":len(rows),"classes":CLASSES,
                   "support":"independent model review against held extracts; no human expert label", "heads":out,
                   "memory":guard.check("v6_evidence_complete",health=True)})
    finally:
        if close:=getattr(checkpoint,"close",None):
            close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    sub=cli.add_subparsers(dest="mode",required=True)
    collect=sub.add_parser("freeze")
    check=sub.add_parser("evaluate")
    for parser in (collect,check):
        parser.add_argument("packet",type=Path)
        parser.add_argument("key",type=Path)
    collect.add_argument("--origin",nargs=2,type=Path,action="append",required=True)
    collect.add_argument("--per-arm",type=int,default=3)
    for field in ("labels","model","cache","heads","output"):
        check.add_argument(field,type=Path)
    args=cli.parse_args()
    (freeze if args.mode=="freeze" else evaluate)(args)
