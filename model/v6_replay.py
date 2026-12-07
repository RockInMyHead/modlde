"""Measure KL to the unchanged 27B on the neutral replay prompts."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from model.prefix_v6 import read_activation
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json, pinned_inputs
from model.train_v6 import contrasts, load_rows, module_and_forward, targets
from model.training_v4 import hashed


def run(args):
    settings=json.loads((args.adapter/"result.json").read_text())
    notes=settings["recipe"]
    if notes["replay_sha256"]!=hashed(args.replay) or notes["manifest_sha256"]!=hashed(args.manifest):
        raise ValueError("The replay or D1 manifest differs from the training receipt")
    with ExitStack() as stack:
        checkpoint=open_checkpoint(args.model)
        if close:=getattr(checkpoint,"close",None):
            stack.callback(close)
        if checkpoint.fingerprint!=notes["model"]:
            raise ValueError("Replay has a different native checkpoint")
        guard=HostBudget(args.report.parent)
        tokenizer=load_tokenizer(checkpoint.root,{"trust_remote_code":False})
        allowed=[row|{"record_id":row["id"]} for line in args.replay.read_text().splitlines()
                 if (row:=json.loads(line))["category"]=="general_replay"]
        rows=targets(tokenizer,allowed)
        manifest=json.loads(args.manifest.read_text())
        original=[*targets(tokenizer,load_rows(args.data,manifest,"train","s2")),
                  *targets(tokenizer,load_rows(args.data,manifest,"dev","s2")),
                  *contrasts(tokenizer,load_rows(args.data,manifest,"dev","s3"))]
        root=args.adapter/"prefix"
        state=json.loads((root/"progress.json").read_text())
        if state["identity"]["input"]!=pinned_inputs([*original,*rows],checkpoint.fingerprint):
            raise ValueError("Neutral prefix has different prompt tokens or ordering")
        width=state["identity"]["shard_rows"]
        hidden=[]
        for index,row in enumerate(rows,len(original)):
            shard,offset=divmod(index,width)
            if state["bounds"][shard]!=63:
                raise ValueError("Neutral prefix has not been built")
            x=read_activation(root/"63"/f"{shard:04}.safetensors",offset)
            if x.shape[1]!=len(row["tokens"]):
                raise ValueError("Neutral prefix token count differs from the frozen prompt")
            hidden.append(x)
        fixed=checkpoint.block(63)
        norm,head=checkpoint.norm_and_head()
        reference=[step(fixed,h)[0,row["first"]:] for h,row in zip(hidden,rows,strict=True)]
        mx.eval(reference)
        del fixed
        results={}
        for arm in args.arms:
            path=args.adapter/arm/"weights.safetensors"
            data=settings["arms"][arm]
            if data["selected_sha256"]!=hashed(path):
                raise ValueError("Selected weights differ from their receipt")
            module,motion=module_and_forward(checkpoint,arm,notes["recurrent_width"],notes["recurrent_iterations"],notes["lora"]["rank"])
            module.update(tree_unflatten(mx.load(str(path))))
            per_prompt={}
            for h,base,row in zip(hidden,reference,rows,strict=True):
                now=motion(h)[0,row["first"]:]
                expected=mx.array(row["labels"])
                divergence, matches, baseline_loss, adapted_loss=0.,0,0.,0.
                for j in range(0,len(row["labels"]),32):
                    a=head(norm(base[j:j+32])).astype(mx.float32)
                    b=head(norm(now[j:j+32])).astype(mx.float32)
                    logp=a-mx.logsumexp(a,axis=-1,keepdims=True)
                    logq=b-mx.logsumexp(b,axis=-1,keepdims=True)
                    divergence+=mx.sum(mx.exp(logp)*(logp-logq)).item()
                    matches+=(mx.argmax(a,axis=-1)==mx.argmax(b,axis=-1)).sum().item()
                    baseline_loss+=nn.losses.cross_entropy(a,expected[j:j+32],reduction="sum").item()
                    adapted_loss+=nn.losses.cross_entropy(b,expected[j:j+32],reduction="sum").item()
                per_prompt[row["id"]]={"positions":len(row["labels"]),"kl_sum_nats":divergence,"same_argmax":matches,
                                       "base_nll_sum":baseline_loss,"adapted_nll_sum":adapted_loss}
            tokens=sum(p["positions"] for p in per_prompt.values())
            results[arm]={"selected_epoch":data["selected_epoch"],"mean_kl_nats":sum(p["kl_sum_nats"] for p in per_prompt.values())/tokens,
                          "same_argmax":sum(p["same_argmax"] for p in per_prompt.values()),"positions":tokens,
                          "prompts":per_prompt,"memory":guard.check("neutral_replay",health=True)}
            del module,motion
            mx.clear_cache()
        atomic_json(args.report,{"scope":"teacher-forced distribution drift on six neutral prompts; no training regularizer",
                                "replay_sha256":notes["replay_sha256"],"arms":results})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("model","adapter","replay","data","manifest","report"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--arms",nargs="+",default=("lora","recurrent","additive"))
    run(cli.parse_args())
