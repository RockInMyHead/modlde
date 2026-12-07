"""Full-response V4 SFT on native 27B and an SSD-backed prefilled prefix."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map, tree_unflatten
import numpy as np

from model.cross_attention_v4 import LegalSourceAttention
from model.stream27 import load_tokenizer, log, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json, fetch_native_block, pinned_inputs, staged_layers
from model.train27 import attach, snapshot
from model.train_reasoning_v3 import resume_step, save_step
from model.v4_prompts import prompt_tokens, render_prompt


SEED = 83611
LORA = {"rank": 56, "scale": 4.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "self_attn.v_proj"]}



class ReasoningV4(nn.Module):
    """Zero-initialized gated residual with a per-token RMS bound."""

    def __init__(self, hidden, width=128, iterations=1, limit=.12, fixed_input=False):
        super().__init__()
        self.iterations = iterations
        self.limit = limit
        self.fixed_input = fixed_input
        self.down = nn.Linear(hidden, width, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)
        self.gate = nn.Linear(hidden, 1)
        self.gate.weight = mx.zeros_like(self.gate.weight)
        self.gate.bias = mx.zeros_like(self.gate.bias)

    def __call__(self, hidden):
        initial = hidden
        for _ in range(self.iterations):
            full = (initial if self.fixed_input else hidden).astype(mx.float32)
            normalized = mx.fast.rms_norm(full, None, 1e-6)
            residual = self.up(nn.silu(self.down(normalized)))
            absolute_bound = self.limit * mx.sqrt(mx.mean(full**2, axis=-1, keepdims=True) + 1e-8)
            rms = mx.sqrt(mx.mean(residual**2, axis=-1, keepdims=True) + 1e-8)
            residual = residual * mx.minimum(1.0, absolute_bound / rms)
            hidden = hidden + (mx.sigmoid(self.gate(normalized)) * residual).astype(hidden.dtype)
        return hidden


def hashed(path):
    return sha256(path.read_bytes()).hexdigest()



def source_span(tokenizer, row, prompt):
    if not row["document"]:
        return None
    formatted = render_prompt(tokenizer, row)
    start = formatted.index("Выдержка из источника:\n") + len("Выдержка из источника:\n")
    end = start + len(row["document"])
    if formatted[start:end] != row["document"]:
        raise ValueError("The exact source must remain intact inside the prompt")
    raw = tokenizer._tokenizer(formatted, add_special_tokens=False, return_offsets_mapping=True)
    if raw["input_ids"] != prompt:
        raise ValueError("Fast tokenizer offsets do not align with the trained prompt IDs")
    positions = [index for index, (left, right) in enumerate(raw["offset_mapping"])
                 if start <= left < right <= end]
    if not positions or positions[-1] >= len(prompt) - 1:
        raise ValueError("Cannot isolate source tokens before the answer")
    return positions[0], positions[-1] + 1


def prepare_tokens(tokenizer, rows, with_source=False):
    ready = []
    for row in rows:
        prompt = prompt_tokens(tokenizer, row)
        answer = tokenizer.encode(row["answer"], add_special_tokens=False)
        labels = [*answer, tokenizer.eos_token_id]
        tokens = [*prompt, *answer]
        if len(tokens) > 640 or len(labels) > 192:
            raise ValueError(f"{row['id']} needs {len(tokens)} sequence / {len(labels)} target tokens")
        span = source_span(tokenizer, row, prompt) if with_source else None
        ready.append({"id": row["id"], "tokens": tokens, "first": len(prompt) - 1,
                      "labels": labels, "source_span": span})
    return ready


def prefix(checkpoint, rows, store, guard, prefetch=True):
    """Read each native block once for the complete collection of microbatches."""
    manifest = store.root / "progress.json"
    identity = pinned_inputs(rows, checkpoint.fingerprint)
    if manifest.exists():
        progress = json.loads(manifest.read_text())
        if progress["identity"] != identity or not 0 <= progress["boundary"] <= 63:
            raise ValueError("This SSD checkpoint was made for different token sequences")
        if store.file(progress["boundary"]).stat().st_size != progress["bytes"]:
            raise ValueError("SSD checkpoint has a missing or incomplete boundary")
    else:
        uniques, embedding = checkpoint.embedding_table([t for row in rows for t in row["tokens"]])
        states = [embedding[mx.array(np.searchsorted(uniques, row["tokens"]))][None] for row in rows]
        size = store.write(0, states)
        progress = {"boundary": 0, "bytes": size, "network_weight_bytes": 0,
                    "ssd_written_bytes": size, "ssd_read_bytes": 0, "seconds": 0.0, "identity": identity}
        atomic_json(manifest, progress)
        del states, embedding
    begin = monotonic()
    elapsed_before = progress["seconds"]
    with staged_layers(range(progress["boundary"], 63),
                       lambda index: fetch_native_block(checkpoint, index), prefetch) as stages:
        for index, raw in stages:
            guard.check(f"prefill_before_{index}", health=index % 8 == 0)
            hidden = store.read(index)
            block = raw.block(index)
            following = []
            for entry in hidden:
                activation = step(block, entry)
                mx.eval(activation)
                following.append(activation)
            written = store.write(index + 1, following)
            progress["ssd_read_bytes"] += progress["bytes"]
            progress["ssd_written_bytes"] += written
            progress["network_weight_bytes"] += sum(checkpoint.table[k][-1] for k in checkpoint.groups[index])
            progress.update(boundary=index + 1, bytes=written, seconds=elapsed_before + monotonic() - begin)
            atomic_json(manifest, progress)
            store.file(index).unlink(missing_ok=True)
            del raw, hidden, block, following, activation
            mx.clear_cache()
            sample = guard.check(f"prefill_after_{index}")
            if index % 8 == 0 or index == 62:
                log(phase="full_prefix", examples=len(rows), memory=sample, **progress)
    return store.read(63), progress


def arm_module(checkpoint, name):
    block = checkpoint.block(63)
    if name == "lora":
        adapted = attach(block, LORA)
        return adapted, lambda states, row: step(adapted, states)
    elif name in ("reasoning", "recurrent", "additive"):
        adapted = ReasoningV4(checkpoint.args.hidden_size,
                              iterations=1 if name == "reasoning" else 2, fixed_input=name == "additive")
        return adapted, lambda states, row: step(block, adapted(states))
    elif name == "cross":
        adapted = LegalSourceAttention(checkpoint.args.hidden_size)
        return adapted, lambda states, row: step(block, adapted(states, row["source_span"], row["first"]))
    else:
        raise ValueError(f"Unknown training arm {name}")


def evaluate(forward, head, norm, dataset):
    weighted, tokens = 0.0, 0
    started = monotonic()
    for row, h in dataset:
        values = head(norm(forward(h, row)[:, row["first"]:]))[0].astype(mx.float32)
        label = mx.array(row["labels"])
        total = nn.losses.cross_entropy(values, label, reduction="sum").item()
        weighted += total
        tokens += len(row["labels"])
    return {"nll": weighted / tokens, "target_tokens": tokens, "seconds": monotonic() - started}


def select(path, optimizer_identity, weights, dev, update):
    temporary = path.with_suffix(".tmp.safetensors")
    metadata = {"identity": json.dumps(optimizer_identity), "dev": json.dumps(dev), "update": str(update)}
    mx.save_safetensors(str(temporary), weights, metadata)
    os.replace(temporary, path)


def optimize(arm, checkpoint, head, norm, train, dev, guard, settings, folder):
    started = monotonic()
    folder.mkdir(exist_ok=True)
    best_file = folder / "weights.safetensors"
    resume_file = folder / "resume.safetensors"
    mx.reset_peak_memory()
    mx.random.seed(SEED)
    module, motion = arm_module(checkpoint, arm)
    initial = snapshot(module)
    start_dev = evaluate(motion, head, norm, dev)
    identity = settings | {"arm": arm}
    if arm == "cross":
        identity["evidence_attention"] = "source_span_only_w64_v1"
    optimizer = optim.AdamW(learning_rate=settings["learning_rate"], weight_decay=.01)
    resumed = resume_step(resume_file, module, optimizer, identity)
    best = start_dev
    best_update = 0
    if best_file.exists():
        _, metadata = mx.load(str(best_file), return_metadata=True)
        if json.loads(metadata["identity"]) != identity:
            raise ValueError("Checkpoint metadata differs from this training arm")
        best = json.loads(metadata["dev"])
        best_update = int(metadata["update"])
        if best_update > resumed:
            raise ValueError("Selected weights are newer than their optimizer checkpoint")

    def validate(update):
        nonlocal best
        evaluation = evaluate(motion, head, norm, dev)
        log(phase="validation", arm=arm, update=update, **evaluation)
        if not best_file.exists() or evaluation["nll"] < best["nll"]:
            best = evaluation
            select(best_file, identity, snapshot(module), best, update)

    # A process can exit after the optimizer write but before the validation write.
    if resumed > best_update and (resumed % 8 == 0 or resumed == settings["steps"]):
        validate(resumed)

    def loss(model, row, states):
        def forward(parameters, hidden):
            model.update(parameters)
            return motion(hidden, row)

        hidden = mx.checkpoint(forward)(model.trainable_parameters(), states)
        scores = head(norm(hidden[:, row["first"]:]))[0].astype(mx.float32)
        return nn.losses.cross_entropy(scores, mx.array(row["labels"]), reduction="sum")

    grad = nn.value_and_grad(module, loss)
    backward_seconds = optimization_seconds = 0.0
    trained_tokens = input_tokens = 0
    order = []
    for epoch in range(math.ceil(settings["steps"] * 4 / len(train)) + 1):
        samples = list(train)
        random.Random(SEED + epoch).shuffle(samples)
        order.extend(samples)
    for row, _ in order[:resumed * 4]:
        trained_tokens += len(row["labels"])
        input_tokens += len(row["tokens"])
    previous_target_tokens = trained_tokens
    for update in range(resumed + 1, settings["steps"] + 1):
        batch = order[(update - 1) * 4:update * 4]
        total_targets, total_loss = 0, 0.0
        accumulated = None
        for row, hidden in batch:
            guard.check("before_v4_backward")
            begin = monotonic()
            value, part = grad(module, row, hidden)
            mx.eval(value, part)
            backward_seconds += monotonic() - begin
            total_loss += value.item()
            total_targets += len(row["labels"])
            input_tokens += len(row["tokens"])
            if not math.isfinite(total_loss):
                raise RuntimeError("Training response loss is nonfinite")
            accumulated = part if accumulated is None else tree_map(mx.add, accumulated, part)
            mx.eval(accumulated)
            guard.check("after_v4_backward")
        begin = monotonic()
        normalized = tree_map(lambda g: g / total_targets, accumulated)
        clipped, magnitude = optim.clip_grad_norm(normalized, 1.)
        if not mx.isfinite(magnitude).item():
            raise RuntimeError("Training gradient is nonfinite, optimizer checkpoint was preserved")
        optimizer.update(module, clipped)
        mx.eval(module.trainable_parameters(), optimizer.state, magnitude)
        optimization_seconds += monotonic() - begin
        trained_tokens += total_targets
        save_step(resume_file, module, optimizer, {"identity": identity, "update": update})
        if update % 4 == 0:
            log(phase="update", arm=arm, update=update, target_tokens=trained_tokens,
                mean_loss=total_loss / total_targets, backward_seconds=backward_seconds,
                optimization_seconds=optimization_seconds, memory=guard.check("v4_update", health=True))
        if update % 8 == 0 or update == settings["steps"]:
            validate(update)
    weights, metadata = mx.load(str(best_file), return_metadata=True)
    module.update(tree_unflatten(weights))
    reloaded = evaluate(motion, head, norm, dev)
    assert abs(json.loads(metadata["dev"])["nll"] - reloaded["nll"]) < 1e-7
    elapsed = monotonic() - started
    result = {"selected_step": int(metadata["update"]), "steps": settings["steps"], "resumed_at": resumed,
              "parameters": sum(t.size for t in initial.values()),
              "changed_parameters": sum((weights[name] != original).sum().item() for name, original in initial.items()),
              "selected_sha256": hashed(best_file), "initial_dev": start_dev, "selected_dev": reloaded,
              "target_tokens": trained_tokens, "input_tokens": input_tokens, "seconds": elapsed,
              "target_tokens_per_second": (trained_tokens - previous_target_tokens) / elapsed,
              "checkpoint_recomputation_and_backward_seconds": backward_seconds,
              "optimizer_math_seconds": optimization_seconds, "memory": guard.check("v4_arm_complete", health=True)}
    log(phase="arm_complete", arm=arm, **result)
    return result


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    guard = HostBudget(args.output)
    checkpoint = open_checkpoint(args.model)
    tok = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    manifest = json.loads((args.data / "manifest.json").read_text())
    splits = {}
    for name in ("train", "dev"):
        path = args.data / f"{name}.jsonl"
        if hashed(path) != manifest[name]["sha256"]:
            raise ValueError(f"{name} split differs from its manifest")
        splits[name] = prepare_tokens(tok, [json.loads(line) for line in path.read_text().splitlines()],
                                      with_source="cross" in args.arms)
    inputs = [*splits["train"], *splits["dev"]]
    log(phase="setup", rows=len(inputs), max_tokens=max(len(r["tokens"]) for r in inputs))
    activations, prep = prefix(checkpoint, inputs, ActivationStore(args.output / "ssd"), guard)
    norm, head = checkpoint.norm_and_head()
    train_size = len(splits["train"])
    train, dev = list(zip(inputs[:train_size], activations[:train_size], strict=True)), list(
        zip(inputs[train_size:], activations[train_size:], strict=True))
    settings = {"model": checkpoint.fingerprint, "train_sha256": manifest["train"]["sha256"],
                "dev_sha256": manifest["dev"]["sha256"], "steps": args.steps, "learning_rate": 2e-4,
                "seed": SEED, "lora": LORA, "reasoning_cap": .12}
    result_file = args.output / "result.json"
    result = json.loads(result_file.read_text()) if result_file.exists() else {"recipe": settings, "prefix": prep, "arms": {}}
    if result["recipe"] != settings:
        raise ValueError("Use a new checkpoint root for a different training recipe")
    for arm in args.arms:
        if arm not in result["arms"]:
            result["arms"][arm] = optimize(arm, checkpoint, head, norm, train, dev, guard, settings, args.output / arm)
            atomic_json(result_file, result)
            mx.clear_cache()
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--steps", type=int, choices=range(20, 51), default=24)
    cli.add_argument("--arms", nargs="+", choices=("reasoning", "lora", "recurrent", "cross", "additive"), default=("reasoning", "lora"))
    run(cli.parse_args())
