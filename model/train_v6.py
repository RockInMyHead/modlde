"""Matched native 27B S2 runs with immutable epoch boundaries and blind dev selection."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import json
import math
from pathlib import Path
import random
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map, tree_unflatten

from benchmarks.v4_decode import StageReader
from model.prefix_v6 import ShardedPrefix
from model.stream27 import load_tokenizer, log, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json
from model.train27 import attach, snapshot
from model.train_reasoning_v3 import resume_step, save_step
from model.training_v4 import LORA, SEED, ReasoningV4, hashed, select
from model.v4_prompts import prompt_tokens


def load_rows(root, manifest, split, task):
    path = root / f"{split}-{task}.jsonl"
    if hashed(path) != manifest[split][task]["sha256"]:
        raise ValueError(f"{split}-{task} differs from its manifest")
    return [json.loads(line) for line in path.read_text().splitlines()]


def targets(tok, rows):
    ready = []
    for row in rows:
        prefix = prompt_tokens(tok, row)
        answer = tok.encode(row["answer"], add_special_tokens=False)
        quote = row.get("quote")
        if quote and not row["answer"].endswith("\n\n" + quote):
            raise ValueError(f"Missing literal quote at the end of {row['record_id']}")
        conclusion = row["answer"][:-(len(quote)+2)] if quote else row["answer"]
        boundary = len(tok.encode(conclusion, add_special_tokens=False))
        if len(answer)+1 > 256 or len(prefix)+len(answer) > 640:
            raise ValueError(f"Target cannot be observed in full: {row['record_id']}")
        ready.append({"id": row["record_id"], "tokens": [*prefix, *answer], "labels": [*answer, tok.eos_token_id],
                      "first": len(prefix)-1, "conclusion": boundary, "has_quote": bool(quote)})
    return ready


def contrasts(tok, rows):
    prepared = []
    for row in rows:
        options = [tok.encode(row[key].split("\n\n", 1)[0], add_special_tokens=False) + [tok.eos_token_id]
                   for key in ("chosen", "rejected")]
        different = next(i for i, (a, b) in enumerate(zip(*options)) if a != b)
        left, right = options
        prepared.append({"id": row["record_id"], "family": row["family"], "rule": row["rule"],
                         "tokens": prompt_tokens(tok, row) + left[:different],
                         "chosen": left[different], "rejected": right[different]})
    if any(n != 2 for n in Counter(row["family"] for row in prepared).values()):
        raise ValueError("Every dev contrast family needs two mirrored prompts")
    return prepared


def module_and_forward(checkpoint, arm, width, iterations, rank):
    frozen = checkpoint.block(63)
    if arm == "lora":
        adapter = attach(frozen, LORA | {"rank": rank})
        return adapter, lambda states: step(adapter, states)
    if arm == "independent":
        adapter = nn.Sequential(*(ReasoningV4(checkpoint.args.hidden_size,width=width//2) for _ in range(2)))
    else:
        adapter = ReasoningV4(checkpoint.args.hidden_size, width=width,
                              iterations=1 if arm == "reasoning" else iterations,fixed_input=arm == "additive")
    return adapter, lambda states: step(frozen, adapter(states))


def eval_targets(motion, head, norm, dataset, store, start):
    losses, counts, correct = Counter(), Counter(), Counter()
    exact_quotes = 0
    quote_totals, quote_hits = Counter(), Counter()
    for i, row in enumerate(dataset, start):
        h = motion(store.read(i))[0, row["first"]:]
        labels = mx.array(row["labels"])
        quote_exact = True
        for j in range(0, len(row["labels"]), 64):
            logits = head(norm(h[j:j+64])).astype(mx.float32)
            expected = labels[j:j+64]
            values = nn.losses.cross_entropy(logits, expected, reduction="none").tolist()
            matches = (mx.argmax(logits, axis=-1) == expected).tolist()
            for k, (value, match) in enumerate(zip(values, matches, strict=True), j):
                part = "eos" if k == len(row["labels"])-1 else "conclusion" if k < row["conclusion"] else "quote"
                losses[part] += value
                counts[part] += 1
                correct[part] += int(match)
                if part == "quote":
                    quote_exact &= match
        exact_quotes += int(quote_exact and row["has_quote"])
        if row["has_quote"] and "quote_seen" in row:
            group = "present_in_training" if row["quote_seen"] else "absent_from_training"
            quote_totals[group] += 1
            quote_hits[group] += int(quote_exact)
    result = {"nll": sum(losses.values())/sum(counts.values()), "tokens": dict(counts), "argmax_correct": dict(correct),
            "nll_by_part": {key: losses[key]/n for key,n in counts.items()}, "exact_teacher_forced_quotes":exact_quotes}
    if quote_totals:
        result["teacher_forced_quotes_by_overlap"] = {group:[quote_hits[group],count] for group,count in quote_totals.items()}
    return result


def eval_contrasts(motion, head, norm, dataset, store, start):
    results = defaultdict(list)
    for i, row in enumerate(dataset, start):
        h = motion(store.read(i))[:, -1:]
        pair = head(norm(h))[0,0,mx.array([row["chosen"],row["rejected"]])].astype(mx.float32).tolist()
        results[row["family"]].append({"rule":row["rule"],"margin":pair[0]-pair[1]})
    exact = Counter()
    totals = Counter()
    for family in results.values():
        kind = family[0]["rule"]
        totals[kind] += 1
        exact[kind] += int(all(item["margin"] > 0 for item in family))
    return {"families_both_correct":sum(exact.values()),"families":len(results),
            "macro_by_rule":sum(exact[k]/n for k,n in totals.items())/len(totals),
            "by_rule":{k:[exact[k],n] for k,n in totals.items()},"margins":results}


def sft_loss(motion,head,norm):
    def chunk_loss(hidden, labels):
        # Integer targets are constants in the checkpointed forward.
        def projection(values):
            logits = head(norm(values)).astype(mx.float32)
            return nn.losses.cross_entropy(logits, labels, reduction="sum")

        return mx.checkpoint(projection)(hidden)

    def loss(model,row,state):
        def suffix(params, hidden):
            model.update(params)
            return motion(hidden)[0,row["first"]:]

        hidden = mx.checkpoint(suffix)(model.trainable_parameters(),state)
        target = mx.array(row["labels"])
        return sum(chunk_loss(hidden[j:j+64],target[j:j+64]) for j in range(0,len(row["labels"]),64))

    return loss


def optimize(args, through_epoch, arm, checkpoint, norm, head, store, train, dev, mirror, replay, identity, guard):
    folder = args.output / arm
    folder.mkdir(exist_ok=True)
    spec = identity | {"arm":arm}
    resume = folder / "resume.safetensors"
    mx.random.seed(SEED)
    module, motion = module_and_forward(checkpoint, arm, args.width, args.iterations, args.rank)
    original = snapshot(module)
    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=.01)
    recovered = resume_step(resume,module,optimizer,spec)
    batch_size = 4
    steps = len(train)//batch_size

    def evaluate():
        return {"s2":eval_targets(motion,head,norm,dev,store,len(train)),
                "paired":eval_contrasts(motion,head,norm,mirror,store,len(train)+len(dev)),
                "replay":eval_targets(motion,head,norm,replay,store,len(train)+len(dev)+len(mirror)),
                "memory":guard.check("v6_dev_and_replay",health=True)}

    def record(epoch):
        path = folder / f"epoch-{epoch}.safetensors"
        stats = folder / f"epoch-{epoch}.json"
        if stats.exists():
            loaded = json.loads(stats.read_text())
            if loaded["weights_sha256"] != hashed(path) or loaded["identity"] != spec:
                raise ValueError("An immutable epoch differs from its manifest")
            return loaded
        dev_metrics = evaluate()
        weights = snapshot(module)
        select(path,spec,weights,dev_metrics,epoch*steps)
        restored, _ = mx.load(str(path),return_metadata=True)
        if any(not mx.array_equal(weights[key], restored[key]).item() for key in weights):
            raise RuntimeError("Stored epoch did not reload exactly")
        metrics = {"epoch":epoch,"step":epoch*steps,"identity":spec,"weights_sha256":hashed(path),"dev":dev_metrics,
                   "trained_target_tokens": epoch*sum(len(row["labels"]) for row in train),
                   "parameters":sum(w.size for w in weights.values()),
                   "changed_parameters":sum((w != original[key]).sum().item() for key,w in weights.items())}
        atomic_json(stats,metrics)
        log(phase="v6_epoch", arm=arm, epoch=epoch, step=epoch*steps, s2_nll=dev_metrics["s2"]["nll"],
            paired=dev_metrics["paired"]["by_rule"], replay_nll=dev_metrics["replay"]["nll"], memory=dev_metrics["memory"])
        return metrics

    for epoch in range(recovered//steps + 1):
        if not (folder/f"epoch-{epoch}.json").is_file() and recovered != epoch*steps:
            raise ValueError("A missing epoch cannot be recovered from a later optimizer state")
        record(epoch)

    gradient = nn.value_and_grad(module,sft_loss(motion,head,norm))
    started = monotonic()
    for epoch in range(1,through_epoch+1):
        order = list(range(len(train)))
        random.Random(SEED+epoch).shuffle(order)
        for batch in range(steps):
            update = (epoch-1)*steps + batch+1
            if update <= recovered:
                continue
            accumulated, total, used = None, 0., 0
            for index in order[batch*batch_size:(batch+1)*batch_size]:
                guard.check("v6_before_microbatch")
                row = train[index]
                value, part = gradient(module,row,store.read(index))
                mx.eval(value,part)
                total += value.item()
                used += len(row["labels"])
                accumulated = part if accumulated is None else tree_map(mx.add,accumulated,part)
                mx.eval(accumulated)
                if not math.isfinite(total):
                    raise RuntimeError("Nonfinite S2 loss")
            normalized = tree_map(lambda g: g/used, accumulated)
            clipped, magnitude = optim.clip_grad_norm(normalized,1.)
            if not mx.isfinite(magnitude).item():
                raise RuntimeError("Nonfinite S2 gradient")
            optimizer.update(module,clipped)
            mx.eval(module.trainable_parameters(),optimizer.state)
            if update % 4 == 0 or batch+1 == steps:
                save_step(resume,module,optimizer,{"identity":spec,"update":update})
            if update % 8 == 0 or batch+1 == steps:
                log(phase="v6_s2_update", arm=arm, epoch=epoch, step=update, loss=total/used,
                    seconds=round(monotonic()-started,2), memory=guard.check("v6_update"))
            if batch+1 == steps:
                record(epoch)
    epochs = [json.loads((folder/f"epoch-{i}.json").read_text()) for i in range(through_epoch+1)]
    chosen = max(epochs[1:],key=lambda epoch:(epoch["dev"]["paired"]["families_both_correct"],
                 epoch["dev"]["paired"]["macro_by_rule"],-epoch["dev"]["s2"]["nll"], -epoch["epoch"]))
    selected, _ = mx.load(str(folder/f"epoch-{chosen['epoch']}.safetensors"),return_metadata=True)
    module.update(tree_unflatten(selected))
    select(folder/"weights.safetensors",spec,selected,chosen["dev"],chosen["step"])
    return {"selected_epoch":chosen["epoch"],"selected_sha256":hashed(folder/"weights.safetensors"),
            "epochs":epochs,"run_seconds":monotonic()-started}


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        ownership=stack.enter_context((args.output/"laboratory.lock").open("a"))
        fcntl.flock(ownership.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        checkpoint = open_checkpoint(args.model)
        if close := getattr(checkpoint,"close",None):
            stack.callback(close)
        tok = load_tokenizer(checkpoint.root,{"trust_remote_code":False})
        manifest = json.loads(args.manifest.read_text())
        train = targets(tok,load_rows(args.data,manifest,"train","s2"))
        dev = targets(tok,load_rows(args.data,manifest,"dev","s2"))
        mirror = contrasts(tok,load_rows(args.data,manifest,"dev","s3"))
        replay_rows = [r for line in args.replay.read_text().splitlines() if (r:=json.loads(line))["category"]=="general_replay"]
        replay = targets(tok,[r|{"record_id":r["id"]} for r in replay_rows])
        if len(train) != 500 or len(dev) != 64 or len(mirror) != 62 or not replay:
            raise ValueError("Cannot run the pinned 500/64 D1 and 31-family selection protocol")
        identity = {"model":checkpoint.fingerprint,"manifest_sha256":hashed(args.manifest),"replay_sha256":hashed(args.replay),
                    "seed":SEED,"learning_rate":args.learning_rate,"microbatch":1,"accumulation":4,"logits_chunk":64,
                    "loss":"all_target_cross_entropy_with_eos","recurrent_width":args.width,
                    "recurrent_iterations":args.iterations,"lora":LORA|{"rank":args.rank}}
        log(phase="v6_setup", train=len(train),dev=len(dev),contrasts=len(mirror),replay=len(replay),
            target_tokens=sum(len(row["labels"]) for row in train), max_target=max(len(row["labels"]) for row in train),
            identity=identity)
        guard = HostBudget(args.output)
        store = ShardedPrefix(args.prefix or args.output/"prefix",[*train,*dev,*mirror,*replay],checkpoint.fingerprint)
        reader = StageReader(checkpoint,args.cache,5000)
        store.build(checkpoint,reader,guard)
        log(phase="v6_prefix_complete",shards=store.count,telemetry=reader.telemetry())
        if args.prefix_only:
            return
        norm,head = checkpoint.norm_and_head()
        result_file = args.output/"result.json"
        result = json.loads(result_file.read_text()) if result_file.exists() else {"recipe":identity,"arms":{}}
        if result["recipe"]!=identity:
            raise ValueError("Use a separate checkpoint root for a different training recipe")
        for epoch in range(1,args.epochs+1):
            for arm in args.arms:
                previous = result["arms"].get(arm)
                if previous is None or len(previous["epochs"]) <= epoch:
                    mx.reset_peak_memory()
                    report=optimize(args,epoch,arm,checkpoint,norm,head,store,train,dev,mirror,replay,identity,guard)
                    report["cumulative_run_seconds"]=report["run_seconds"]+(previous or {}).get("cumulative_run_seconds",0.)
                    result["arms"][arm]=report
                    atomic_json(result_file,result)
                    mx.clear_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("model","data","manifest","replay","cache","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--arms",nargs="+",choices=("recurrent","lora","additive"),default=("recurrent","lora","additive"))
    cli.add_argument("--epochs",type=int,choices=(1,2,3),default=3)
    cli.add_argument("--width",type=int,choices=(64,128,256,512,1024),default=128)
    cli.add_argument("--iterations",type=int,choices=(1,2,3,4),default=2)
    cli.add_argument("--rank",type=int,default=56)
    cli.add_argument("--learning-rate",type=float,default=2e-4)
    cli.add_argument("--prefix",type=Path)
    cli.add_argument("--prefix-only",action="store_true")
    run(cli.parse_args())
