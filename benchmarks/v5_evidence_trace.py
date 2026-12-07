"""Measure previously trained evidence heads on real generated legal claims."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

CLAIMS = re.compile(r"[^\n].*?[.!?](?=\s|$)")
LEGAL = re.compile(r"\b(?:суд|инстанц\w+|признал\w*|заключени\w+|срок\w*|отказал\w*)\b",re.I)


def select_claims(answer, maximum):
    ranked=[]
    for match in CLAIMS.finditer(answer):
        text=match.group().strip()
        if len(text)<30 or len(text)>750 or text.startswith(("«",'"',">")):
            continue
        ranked.append((bool(LEGAL.search(text)),len(text),match.span(),text))
    ranked.sort(key=lambda item:(not item[0],item[2][0]))
    return [(span,text) for _,_,span,text in ranked[:maximum]]


def run(args):
    import mlx.core as mx
    from model.evidence_v3 import EvidenceHead
    from model.evidence_v4 import encoded
    from model.stream27 import load_tokenizer, open_checkpoint, step
    from model.stream_engine import ActivationStore, HostBudget, atomic_json
    from model.training_v4 import prefix

    generation=json.loads(args.generation.read_text())
    if generation.get("state")!="complete":
        raise ValueError("Evidence integration requires a finished generation report")
    source={case["prefix"]:case for case in json.loads(args.holdout.read_text())["cases"]}
    if generation["identity"]["holdout_sha256"]!=sha256(args.holdout.read_bytes()).hexdigest():
        raise ValueError("Evidence sources differ from the generator's pinned sources")
    records=[]
    for response in generation["responses"]:
        case=source[response["case"]]
        for index,(span,claim) in enumerate(select_claims(response["answer"],args.per_arm)):
            records.append(case|{"id":f"{response['case']}:{response['arm']}:{index}",
                                 "answer_span":span,"claim":claim,"arm":response["arm"]})
    if not records:
        raise ValueError("No complete assertions were found")
    checkpoint=open_checkpoint(args.model)
    args.output.mkdir(parents=True,exist_ok=False)
    guard=HostBudget(args.output)
    tokenizer=load_tokenizer(checkpoint.root,{"trust_remote_code":False})
    records=encoded(tokenizer,records)
    values, telemetry=prefix(checkpoint,records,ActivationStore(args.output/"prefix"),guard)
    last=checkpoint.block(63)
    states=[]
    for row,hidden in zip(records,values,strict=True):
        result=step(last,hidden)
        x=mx.fast.rms_norm(result[0,-1].astype(mx.float32),None,1e-6)
        mx.eval(x)
        states.append(x)
    values=mx.stack(states)
    metadata=json.loads((args.heads/"result.json").read_text())
    summaries=[{key:row[key] for key in ("id","arm","claim","answer_span","source_sha256")} for row in records]
    classes=["SUPPORTED","PARTIALLY_SUPPORTED","CONTRADICTED","INSUFFICIENT_EVIDENCE"]
    for name in ("linear","mlp"):
        path=args.heads/(name+".safetensors")
        info=metadata["heads"][name]
        if sha256(path.read_bytes()).hexdigest()!=info["weights_sha256"]:
            raise ValueError(f"{name} checkpoint diverges")
        network=EvidenceHead(values.shape[-1],0 if name=="linear" else 16)
        network.load_weights(str(path))
        probs=mx.softmax(network(values)/info["temperature"],axis=-1).tolist()
        for row,vector in zip(summaries,probs,strict=True):
            row[name]={"label":classes[max(range(len(classes)),key=lambda i:vector[i])],
                       "probabilities":dict(zip(classes,vector,strict=True))}
    atomic_json(args.output/"trace.json",{"case":generation["case"],"claims":summaries,
                "generation_sha256":sha256(args.generation.read_bytes()).hexdigest(),
                "qualification":"experimental predictions on generated text; no human truth labels",
                "prefix_io":telemetry,"memory":guard.check("finished_evidence_trace",health=True)})
    if hasattr(checkpoint,"close"):
        checkpoint.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("model","heads","holdout","generation","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--per-arm",type=int,choices=(1,2,3),default=2)
    run(cli.parse_args())
