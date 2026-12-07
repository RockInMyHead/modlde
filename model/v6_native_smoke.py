"""Exercise the full-target objective and checkpoint restore on real D1 activations."""
import argparse
import json
from pathlib import Path
from time import sleep, monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from benchmarks.v4_decode import StageReader
from model.prefix_v6 import read_activation
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json, staged_layers
from model.train27 import snapshot
from model.train_reasoning_v3 import resume_step, save_step
from model.train_v6 import load_rows, module_and_forward, sft_loss, targets
from model.training_v4 import SEED, hashed


def capture(root,index):
    for _ in range(10):
        progress=json.loads((root/"progress.json").read_text())
        shard,offset=divmod(index,progress["identity"]["shard_rows"])
        boundary=progress["bounds"][shard]
        try:
            if boundary>=0:
                value=read_activation(root/f"{boundary:02}"/f"{shard:04}.safetensors",offset)
                return boundary,value
        except FileNotFoundError:
            pass
        sleep(.1)
    raise RuntimeError("The active prefix did not expose a committed shard")


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    guard=HostBudget(args.output)
    checkpoint=open_checkpoint(args.model)
    try:
        tok=load_tokenizer(checkpoint.root,{"trust_remote_code":False})
        rows=targets(tok,load_rows(args.data,json.loads(args.manifest.read_text()),"train","s2"))
        # Include the longest answer to exercise the new 256-token limit.
        indices=sorted(range(len(rows)),key=lambda i:(-len(rows[i]["labels"]),i))[:4]
        snapshots=[capture(args.prefix,i) for i in indices]
        bounds=[index for index,_ in snapshots]
        hiddens=[value for _,value in snapshots]
        reader=StageReader(checkpoint,args.cache,0)
        with staged_layers(range(min(bounds),63),reader,True) as layers:
            for index,raw in layers:
                block=raw.block(index)
                for j,boundary in enumerate(bounds):
                    if boundary<=index:
                        hiddens[j]=step(block,hiddens[j])
                        mx.eval(hiddens[j])
                del block,raw
                mx.clear_cache()
                guard.check(f"v6_smoke_layer_{index}")
        norm,head=checkpoint.norm_and_head()
        result={"scope":"one native update of four real D1 records; no holdout or legal improvement claim",
                "record_ids":[rows[i]["id"] for i in indices],"start_boundaries":bounds,"results":{}}
        settings = [(arm,arm,128,2,56) for arm in ("recurrent","lora","additive")]
        if args.scaling:
            settings = [(f"w{width}-k2","recurrent",width,2,56) for width in (64,256,512,1024)]
            settings += [(f"w128-k{k}","recurrent",128,k,56) for k in (1,3,4)]
            settings.append(("independent-two-width64","independent",128,2,56))
        for name,arm,width,iterations,rank in settings:
            started=monotonic()
            mx.reset_peak_memory()
            mx.random.seed(SEED)
            module,motion=module_and_forward(checkpoint,arm,width,iterations,rank)
            initial=snapshot(module)
            loss=sft_loss(motion,head,norm)
            gradient=nn.value_and_grad(module,loss)
            grads=None
            sums=[]
            for row,values in zip((rows[i] for i in indices),hiddens,strict=True):
                value,part=gradient(module,row,values)
                mx.eval(value,part)
                grads=part if grads is None else tree_map(mx.add,grads,part)
                mx.eval(grads)
                sums.append(value.item())
                guard.check(f"v6_smoke_{arm}")
            used=sum(len(rows[i]["labels"]) for i in indices)
            normalized=tree_map(lambda g:g/used,grads)
            clipped,norm_value=optim.clip_grad_norm(normalized,1.)
            if not mx.isfinite(norm_value).item() or norm_value.item()==0:
                raise RuntimeError("Native smoke did not obtain a finite nonzero gradient")
            optimizer=optim.AdamW(learning_rate=2e-4,weight_decay=.01)
            optimizer.update(module,clipped)
            mx.eval(module.trainable_parameters(),optimizer.state)
            weights=snapshot(module)
            identity={"arm":arm,"model":checkpoint.fingerprint,"scope":"smoke","rows":result["record_ids"],
                      "width":width,"iterations":iterations,"rank":rank}
            saved=args.output/f"{name}.safetensors"
            save_step(saved,module,optimizer,{"identity":identity,"update":1})
            if resume_step(saved,module,optimizer,identity)!=1:
                raise RuntimeError("Native smoke optimizer step did not reload")
            restored=snapshot(module)
            if any(not mx.array_equal(weights[key],restored[key]).item() for key in weights):
                raise RuntimeError("Native smoke saved weights did not reload exactly")
            post=sum(loss(module,rows[i],values).item() for i,values in zip(indices,hiddens,strict=True))/used
            result["results"][name]={"configuration":identity,"parameters":sum(w.size for w in weights.values()),
                                    "target_tokens":used,"gradient_norm":norm_value.item(),"pre_nll":sum(sums)/used,
                                    "post_nll_same_rows":post,"seconds":monotonic()-started,
                                    "changed_parameters":sum((weights[key]!=initial[key]).sum().item() for key in weights),
                                    "sha256":hashed(saved),"memory":guard.check("v6_smoke_checkpoint",health=True)}
            atomic_json(args.output/"result.json",result)
            del module,loss,gradient,optimizer,motion,weights,restored,grads
            mx.clear_cache()
    finally:
        if close:=getattr(checkpoint,"close",None):
            close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("model","data","manifest","prefix","cache","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--scaling",action="store_true")
    run(cli.parse_args())
