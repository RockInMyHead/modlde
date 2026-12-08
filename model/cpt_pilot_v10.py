"""Run an exact-token CPT pilot with frozen 27B and attention LoRA."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic

import mlx.core as mx

from model.cpt_v9 import inputs, loss
from model.expand_stream_v3 import case_gradient, configure, forward_case
from model.stream27 import load_tokenizer, open_checkpoint
from model.stream_engine import ActivationStore, HostBudget, atomic_json, spilled_prefix
from model.train27 import snapshot


def examples(path, target, width):
    consumed = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            for offset in range(0, len(row["tokens"])-1, width):
                ids = row["tokens"][offset:offset+width+1]
                n = min(len(ids)-1, target-consumed)
                if n <= 0:
                    continue
                consumed += n
                yield {"id": row["id"], "tokens": ids[:n], "labels": ids[1:n+1]}
                if consumed == target:
                    return
    raise ValueError(f"Only {consumed} target tokens available")


def batches(rows, width):
    for i in range(0,len(rows),width):
        yield rows[i:i+width]


def save(adapted, path):
    temporary = path.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(temporary), {f"{i}.{key}": v for i, block in adapted.items() for key,v in block.items()})
    temporary.replace(path)


def load(path):
    blocks = {}
    for key, tensor in mx.load(str(path)).items():
        layer, name = key.split(".", 1)
        blocks.setdefault(int(layer), {})[name] = tensor
    return blocks


def run(args):
    started = monotonic()
    args.output.mkdir()
    guard = HostBudget(args.output)
    mx.random.seed(719239)
    checkpoint = open_checkpoint(args.model)
    train = list(examples(args.corpus, args.tokens, args.sequence))
    _, validation = inputs(args.validation, load_tokenizer(checkpoint.root, {"trust_remote_code": False}), 48)
    blocks = list(range(56,64))
    modes = dict.fromkeys(blocks, "attention")
    original = {i: snapshot(configure(checkpoint.block(i), args.rank, "attention")) for i in blocks}
    adapted = {i: params.copy() for i,params in original.items()}
    guard.check("v10_validation_preflight", health=True)
    (held,), _ = spilled_prefix(checkpoint, [validation], blocks[0], ActivationStore(args.output/"held"), guard)
    norm, head = checkpoint.norm_and_head()
    validation_store = ActivationStore(args.output/"validation-forward")

    def validation_loss(params):
        return loss(head,norm,forward_case(checkpoint,params,modes,blocks,held,validation_store,args,guard),
                    validation).item()

    before = validation_loss(adapted)
    progress = {"processed_tokens":0,"optimizer_steps":0,"held_nll_before":before,"budget":args.tokens}
    weighted_total = 0.0
    for step, group in enumerate(batches(train, args.accumulate),1):
        guard.check(f"pilot_step_{step}",health=True)
        directory = args.output/f"step-{step}"
        directory.mkdir()
        del norm, head
        mx.clear_cache()
        activations, _ = spilled_prefix(checkpoint, group, blocks[0], ActivationStore(directory/"prefix"), guard)
        norm, head = checkpoint.norm_and_head()
        samples = []
        weight = sum(len(row["labels"]) for row in group)
        for j,(row, hidden) in enumerate(zip(group,activations,strict=True)):
            value, stored = case_gradient(checkpoint,adapted,modes,blocks,row,hidden,norm,head,
                                          directory/f"sample-{j}",args,guard,loss=loss)
            n = len(row["labels"])
            weighted_total += value*n
            samples.append((n,stored))
        for i in blocks:
            grads = [([g*n/weight for g in store.read(i)]) for n,store in samples]
            joint = [sum(parts) for parts in zip(*grads,strict=True)]
            magnitude=mx.sqrt(sum((g.astype(mx.float32)**2).sum() for g in joint)).item()
            if not math.isfinite(magnitude):
                raise ValueError(f"Nonfinite gradient: {i}")
            adapted[i] = {key:p-args.rate*g/max(1,magnitude)
                          for (key,p),g in zip(adapted[i].items(),joint,strict=True)}
            mx.eval(adapted[i])
        save(adapted,args.output/"weights.safetensors")
        progress["processed_tokens"] += weight
        progress.update(optimizer_steps=step, mean_train_nll=weighted_total/progress["processed_tokens"],
                        seconds=monotonic()-started,
                        memory=guard.check("v10_checkpoint",health=True))
        atomic_json(args.output/"progress.json",progress)
        print(json.dumps(progress),flush=True)
    restored = load(args.output/"weights.safetensors")
    after = validation_loss(adapted)
    if after != validation_loss(restored):
        raise ValueError("Reloaded validation does not reproduce")
    progress.update(held_nll_after=after,reload_verified=True,
                    changed_parameters={i:sum((p!=original[i][name]).sum().item() for name,p in block.items())
                                        for i,block in adapted.items()},
                    checkpoint_sha256=sha256((args.output/"weights.safetensors").read_bytes()).hexdigest())
    atomic_json(args.output/"result.json",progress)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("model","corpus","validation","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--tokens",type=int,default=10_000)
    cli.add_argument("--accumulate",type=int,default=2)
    cli.add_argument("--sequence",type=int,default=48)
    cli.add_argument("--rate",type=float,default=.0025)
    cli.set_defaults(rank=8,chunk=4)
    run(cli.parse_args())
