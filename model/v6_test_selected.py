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
from model.v6_freeze_epoch import MATCHED_ARMS
from model.train_v6 import contrasts, eval_contrasts, eval_targets, load_rows, module_and_forward, targets
from model.training_v4 import hashed


def run(args):
    selector=args.adapter/"result.json"
    selected=json.loads(selector.read_text())
    recipe=selected["recipe"]
    if recipe["manifest_sha256"]!=hashed(args.manifest):
        raise ValueError("D1 test is from another qualified recipe")
    if args.swap_only and not args.source_swap:
        raise ValueError("A source-swap-only run needs a frozen swap dataset")
    if args.feedback_ablation and (not args.swap_only or "recurrent" not in args.arms):
        raise ValueError("The fixed-feedback ablation requires a pinned swap dataset and the recurrent arm")
    if not args.swap_only and selected.get("completed_steps")!={arm:375 for arm in MATCHED_ARMS}:
        raise ValueError("Freeze the dev selections after all three matched D1 epochs before opening D1 test")
    if args.source_swap:
        if not args.swap_manifest:
            raise ValueError("A source-swap manifest is needed to verify the held data")
        swap_receipt=json.loads(args.swap_manifest.read_text())
        if swap_receipt["sha256"]!=hashed(args.source_swap):
            raise ValueError("The source swap dataset differs from its manifest")
    for arm in args.arms:
        if selected["arms"][arm]["selected_sha256"]!=hashed(args.adapter/arm/"weights.safetensors"):
            raise ValueError(f"{arm} differs from its frozen selection manifest")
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
        test, pairs = [], []
        if not args.swap_only:
            train_quotes={row["quote"] for row in load_rows(args.data,manifest,"train","s2") if row.get("quote")}
            test_rows=load_rows(args.data,manifest,"test","s2")
            test=targets(tokenizer,test_rows)
            for record, original in zip(test,test_rows,strict=True):
                record["quote_seen"]=original.get("quote") in train_quotes
            pairs=contrasts(tokenizer,load_rows(args.data,manifest,"test","s3"))
        swap=[] if not args.source_swap else contrasts(tokenizer,[json.loads(line) for line in args.source_swap.read_text().splitlines()])
        store=ShardedPrefix(args.prefix or args.output/"prefix",[*test,*pairs,*swap],checkpoint.fingerprint)
        store.build(checkpoint,StageReader(checkpoint,args.cache,0),guard)
        norm,head=checkpoint.norm_and_head()
        result={"base_fingerprint":checkpoint.fingerprint,"selection_sha256":hashed(selector),
                "test_s2_sha256":manifest["test"]["s2"]["sha256"] if test else None,
                "test_s3_sha256":manifest["test"]["s3"]["sha256"] if pairs else None,
                "source_swap_sha256":hashed(args.source_swap) if swap else None,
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
                                 "weights_sha256":info["selected_sha256"] if info else None,
                                 "full_s2":eval_targets(motion,head,norm,test,store,0) if test else None,
                                 "paired":eval_contrasts(motion,head,norm,pairs,store,len(test)) if pairs else None,
                                 "source_swap":eval_contrasts(motion,head,norm,swap,store,len(test)+len(pairs)) if swap else None,
                                 "memory":guard.check("v6_frozen_test",health=True)}
            if arm=="recurrent" and args.feedback_ablation:
                # Keep the trained parameters and iteration count, but read h0 at the second step.
                module.fixed_input=True
                result["feedback_ablation"]={"unchanged_weights_sha256":info["selected_sha256"],
                                              "fixed_input_source_swap":eval_contrasts(motion,head,norm,swap,store,0),
                                              "memory":guard.check("v6_fixed_feedback",health=True)}
            atomic_json(args.output/"result.json",result)
            del module,motion
            mx.clear_cache()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("model","data","manifest","cache","adapter","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--arms",nargs="+",choices=MATCHED_ARMS,default=MATCHED_ARMS)
    cli.add_argument("--source-swap",type=Path)
    cli.add_argument("--swap-manifest",type=Path)
    cli.add_argument("--prefix",type=Path)
    cli.add_argument("--swap-only",action="store_true")
    cli.add_argument("--feedback-ablation",action="store_true")
    run(cli.parse_args())
