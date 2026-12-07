"""Use D1 test only after freezing a checkpoint chosen on dev."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

from benchmarks.v4_decode import StageReader
from model.prefix_v6 import ShardedPrefix
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json
from model.train_v6 import contrasts, eval_contrasts, eval_targets, load_rows, module_and_forward, targets
from model.training_v4 import hashed


def run(args):
    selected=json.loads((args.adapter/"result.json").read_text())
    recipe=selected["recipe"]
    if recipe["manifest_sha256"]!=hashed(args.manifest):
        raise ValueError("D1 test is from another qualified recipe")
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        checkpoint=open_checkpoint(args.model)
        if close:=getattr(checkpoint,"close",None):
            stack.callback(close)
        if recipe["model"]!=checkpoint.fingerprint:
            raise ValueError("The selected experiment belongs to another base 27B")
        guard=HostBudget(args.output)
        tokenizer=load_tokenizer(checkpoint.root,{"trust_remote_code":False})
        manifest=json.loads(args.manifest.read_text())
        test=targets(tokenizer,load_rows(args.data,manifest,"test","s2"))
        pairs=contrasts(tokenizer,load_rows(args.data,manifest,"test","s3"))
        store=ShardedPrefix(args.output/"prefix",[*test,*pairs],checkpoint.fingerprint)
        store.build(checkpoint,StageReader(checkpoint,args.cache,0),guard)
        norm,head=checkpoint.norm_and_head()
        result={"test_s2_sha256":manifest["test"]["s2"]["sha256"],"test_s3_sha256":manifest["test"]["s3"]["sha256"],
                "scope":"held out source tasks and first-differing-token comparisons", "arms":{}}
        for arm in ("base",*args.arms):
            mx.reset_peak_memory()
            if arm=="base":
                module=checkpoint.block(63)
                def motion(x):
                    return step(module,x)
                info=None
            else:
                path=args.adapter/arm/"weights.safetensors"
                info=selected["arms"][arm]
                if info["selected_sha256"]!=hashed(path):
                    raise ValueError("Selected adapter differs from its manifest")
                module,motion=module_and_forward(checkpoint,arm,recipe["recurrent_width"],recipe["recurrent_iterations"],recipe["lora"]["rank"])
                module.update(tree_unflatten(mx.load(str(path))))
            result["arms"][arm]={"selected_epoch":info["selected_epoch"] if info else None,
                                 "full_s2":eval_targets(motion,head,norm,test,store,0),
                                 "paired":eval_contrasts(motion,head,norm,pairs,store,len(test)),
                                 "memory":guard.check("v6_frozen_test",health=True)}
            atomic_json(args.output/"result.json",result)
            del module,motion
            mx.clear_cache()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("model","data","manifest","cache","adapter","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--arms",nargs="+",default=("recurrent","lora","additive"))
    run(cli.parse_args())
