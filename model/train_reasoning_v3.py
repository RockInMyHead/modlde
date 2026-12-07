"""Train the V3 residual and matched Q/V LoRA on the pinned 27B."""
import argparse
from collections import defaultdict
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
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from model.reasoning_v3 import LegalReasoningBlock
from model.stream27 import load_tokenizer, log, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json, spilled_prefix
from model.train27 import attach, case_tokens, objective, records, snapshot, statistics


SEED = 36510
LORA = {"rank": 56, "scale": 28.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "self_attn.v_proj"]}


def hashed(path):
    return sha256(path.read_bytes()).hexdigest()


def load_split(data, split):
    path = data / f"{split}.jsonl"
    expected = json.loads((data / "manifest.json").read_text())[split]
    if hashed(path) != expected["sha256"]:
        raise ValueError(f"Dataset split {split} differs from its manifest")
    return records(path)


def group_rows(inputs, states):
    grouped = defaultdict(dict)
    for row, hidden in zip(inputs, states, strict=True):
        grouped[row["id"]][row["label"]] = (row, hidden)
    return grouped


def selection(forward, head, norm, dataset, guard, phase):
    predictions = []
    for index, pair in enumerate(dataset.values()):
        for label, (row, states) in pair.items():
            hidden = forward(states)
            logits = head(norm(hidden[:, row["first"]:])).astype(mx.float32)
            nll = nn.losses.cross_entropy(logits[0], mx.array(row["labels"]), reduction="mean")
            greedy = mx.argmax(logits[0, 0])
            mx.eval(nll, greedy)
            predictions.append({"id": row["id"], "category": row["category"], "label": label,
                                "loss": nll.item(), "prompt_greedy_token": greedy.item()})
        if index % 4 == 0:
            guard.check(phase)
    return predictions


def save_step(path, module, optimizer, progress):
    weights = {"model." + key: value for key, value in snapshot(module).items()}
    optimizer_arrays = {"optimizer." + key: value for key, value in tree_flatten(optimizer.state)}
    temporary = path.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(temporary), weights | optimizer_arrays, {"progress": json.dumps(progress)})
    os.replace(temporary, path)


def resume_step(path, module, optimizer, identity):
    if not path.exists():
        return 0
    data, metadata = mx.load(str(path), return_metadata=True)
    progress = json.loads(metadata["progress"])
    if progress["identity"] != identity:
        raise ValueError("Optimizer resume checkpoint uses a different training split or hyperparameters")
    for prefix in ("model.", "optimizer."):
        values = tree_unflatten([(key.removeprefix(prefix), value) for key, value in data.items() if key.startswith(prefix)])
        if prefix == "model.":
            module.update(values)
        else:
            optimizer.state = values
    return progress["update"]


def train_arm(name, work, checkpoint, train, dev, cached, head, norm, guard, options, identity):
    started = monotonic()
    mx.random.seed(SEED)
    native = checkpoint.block(63)
    if name == "reasoning":
        optimized = LegalReasoningBlock(checkpoint.args.hidden_size, options.width, options.iterations)
        def suffix(states):
            return step(native, optimized(states))
    else:
        optimized = attach(native, LORA)
        def suffix(states):
            return step(optimized, states)

    def forward(parameters, states):
        optimized.update(parameters)
        return suffix(states)

    recomputed = mx.checkpoint(forward)
    first_row, first_states = next(iter(dev.values()))[1]
    expected = cached[first_row["id"]]
    zero = objective(head, norm, suffix(first_states), first_row).item()
    if abs(expected - zero) > 1e-6:
        raise RuntimeError(f"{name} initialization changed native output loss: {expected} -> {zero}")
    if name == "reasoning":
        assert mx.array_equal(first_states, optimized(first_states)).item()
    initial = snapshot(optimized)

    def loss(model, row, states):
        result = recomputed(model.trainable_parameters(), states)
        return objective(head, norm, result, row)

    optimizer = optim.AdamW(learning_rate=options.learning_rate, weight_decay=0.01)
    gradient = nn.value_and_grad(optimized, loss)
    save_dir = work / name
    save_dir.mkdir(exist_ok=True)
    resume_file = save_dir / "resume.safetensors"
    best_file = save_dir / "weights.safetensors"
    resume_identity = identity | {"arm": name}
    resumed = resume_step(resume_file, optimized, optimizer, resume_identity)
    report_file = save_dir / "selection.json"
    if best_file.exists():
        _, selected_metadata = mx.load(str(best_file), return_metadata=True)
        if "selection" in selected_metadata:
            if json.loads(selected_metadata["identity"]) != resume_identity:
                raise ValueError("Selected weights use a different model or training recipe")
            best = json.loads(selected_metadata["selection"])
        else:
            best = json.loads(report_file.read_text())
    else:
        best = {"rank": [-1, -float("inf")], "epoch": 0}
    update = 0
    optimized.train()
    for epoch in range(1, options.epochs + 1):
        order = list(train.values())
        random.Random(SEED + epoch).shuffle(order)
        for start in range(0, len(order), 4):
            update += 1
            if update <= resumed:
                continue
            accumulated = None
            batch = order[start:start + 4]
            for pair in batch:
                losses, gradients = [], []
                for label in (1, 0):
                    guard.check(f"{name}_before_gradient")
                    current, grad = gradient(optimized, *pair[label])
                    mx.eval(current, grad)
                    guard.check(f"{name}_after_gradient")
                    losses.append(current.item())
                    gradients.append(grad)
                if not all(map(math.isfinite, losses)):
                    raise RuntimeError(f"{name} returned a nonfinite loss")
                # Derivative of NLL(gold) + 0.5 * softplus(NLL(gold) - NLL(foil) + 0.25).
                multiplier = .5 * mx.sigmoid(mx.array(losses[0] - losses[1] + .25))
                contribution = tree_map(
                    lambda good, bad: (1 + multiplier) * good - multiplier * bad, *gradients
                )
                accumulated = contribution if accumulated is None else tree_map(mx.add, accumulated, contribution)
                mx.eval(accumulated)
            clipped, magnitude = optim.clip_grad_norm(tree_map(lambda x: x / len(batch), accumulated), 1.0)
            if not math.isfinite(magnitude.item()):
                raise RuntimeError("Nonfinite accumulated gradient")
            optimizer.update(optimized, clipped)
            mx.eval(optimized.trainable_parameters(), optimizer.state)
            memory = guard.check(f"{name}_update", health=True)
            save_step(resume_file, optimized, optimizer, {"update": update, "identity": resume_identity})
            log(phase="update", arm=name, epoch=epoch, update=update, seconds=round(monotonic() - started, 2),
                memory=memory)
        if epoch <= best["epoch"] or update < resumed:
            continue
        optimized.eval()
        scores = statistics(selection(suffix, head, norm, dev, guard, f"{name}_dev"))
        rank = [scores["preferred_true"], -scores["mean_gold_nll"]]
        log(phase="development", arm=name, epoch=epoch, **scores)
        if rank > best["rank"]:
            best = {"rank": rank, "epoch": epoch, "metrics": scores}
            temporary = best_file.with_suffix(".tmp.safetensors")
            mx.save_safetensors(str(temporary), snapshot(optimized),
                               {"selection": json.dumps(best), "identity": json.dumps(resume_identity)})
            os.replace(temporary, best_file)
            atomic_json(report_file, best)
        optimized.train()
    loaded = mx.load(str(best_file))
    optimized.update(tree_unflatten(loaded))
    after = statistics(selection(suffix, head, norm, dev, guard, f"{name}_reload"))
    if best["metrics"] != after:
        raise RuntimeError(f"{name} selected checkpoint changed after reload")
    result = {"epoch": best["epoch"], "updates": update, "resumed_at": resumed,
              "parameters": sum(value.size for value in initial.values()),
              "parameters_changed": sum((loaded[key] != value).sum().item() for key, value in initial.items()),
              "sha256": hashed(best_file), "initial_nll": zero, "dev": after,
              "seconds": round(monotonic() - started, 2), "memory": guard.check(f"{name}_finished")}
    log(phase="arm_complete", arm=name, **result)
    return result


def paired(before, after):
    def compare(rows):
        grouped = defaultdict(dict)
        for row in rows:
            grouped[row["id"]][row["label"]] = row["loss"]
        return {key: pair[1] < pair[0] for key, pair in grouped.items()}
    base, candidate = compare(before), compare(after)
    changes = [int(candidate[key]) - int(value) for key, value in base.items()]
    gained, lost = changes.count(1), changes.count(-1)
    size = len(changes)
    rng = random.Random(SEED)
    boot = sorted(sum(rng.choices(changes, k=size)) / size for _ in range(10000))
    discordant = gained + lost
    p = min(1.0, 2.0 * sum(math.comb(discordant, i) for i in range(min(gained, lost) + 1)) / 2**discordant)
    baseline_tokens = {row["id"]: row["prompt_greedy_token"] for row in before if row["label"]}
    changed_tokens = [{"id": row["id"], "base": baseline_tokens[row["id"]], "candidate": row["prompt_greedy_token"]}
                      for row in after if row["label"] and baseline_tokens[row["id"]] != row["prompt_greedy_token"]]
    return {"gained": gained, "lost": lost, "paired_bootstrap_95ci": [boot[249], boot[9749]],
            "mcnemar_exact_p": p, "changed_first_greedy_tokens": changed_tokens}


def run(options):
    options.output.mkdir(parents=True, exist_ok=True)
    guard = HostBudget(options.output)
    checkpoint = open_checkpoint(options.model)
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    if options.evaluate:
        evaluate(options, guard, checkpoint, tokenizer)
        return
    data = {part: load_split(options.data, part) for part in ("train", "dev")}
    inputs = case_tokens(tokenizer, data, 384)
    log(phase="training_setup", checkpoint=checkpoint.fingerprint, cases={k: len(v) for k, v in data.items()},
        longest=max(len(row["tokens"]) for row in inputs))
    features, progress = spilled_prefix(checkpoint, inputs, 63, ActivationStore(options.output / "train-ssd"), guard)
    groups = {part: group_rows([r for r in inputs if r["arm"] == part],
                               [state for r, state in zip(inputs, features, strict=True) if r["arm"] == part])
              for part in data}
    del features
    norm, head = checkpoint.norm_and_head()
    baseline = checkpoint.block(63)
    observed = selection(lambda states: step(baseline, states), head, norm, groups["dev"], guard, "baseline_dev")
    del baseline
    mx.clear_cache()
    gold_losses = {row["id"]: row["loss"] for row in observed if row["label"]}
    identity = {"model": checkpoint.fingerprint, "train": hashed(options.data / "train.jsonl"),
                "dev": hashed(options.data / "dev.jsonl"), "width": options.width,
                "iterations": options.iterations, "rate": options.learning_rate, "epochs": options.epochs}
    result = {"identity": identity, "baseline": statistics(observed), "ssd": progress}
    for arm in ("reasoning", "lora"):
        result[arm] = train_arm(arm, options.output, checkpoint, groups["train"], groups["dev"], gold_losses,
                                head, norm, guard, options, identity)
        mx.clear_cache()
        atomic_json(options.output / "training.json", result)
    if hasattr(checkpoint, "close"):
        checkpoint.close()


def evaluate(options, guard, checkpoint, tokenizer):
    trained = json.loads((options.output / "training.json").read_text())
    config = trained["identity"]
    assert config["model"] == checkpoint.fingerprint
    rows = load_split(options.data, "test")
    inputs = case_tokens(tokenizer, {"test": rows}, 384)
    features, progress = spilled_prefix(checkpoint, inputs, 63, ActivationStore(options.output / "test-ssd"), guard)
    groups = group_rows(inputs, features)
    norm, head = checkpoint.norm_and_head()
    native = checkpoint.block(63)
    predictions = {"baseline": selection(lambda x: step(native, x), head, norm, groups, guard, "test_baseline")}
    for steps in (1, 2, 4):
        reasoning = LegalReasoningBlock(checkpoint.args.hidden_size, config["width"], steps)
        path = options.output / "reasoning" / "weights.safetensors"
        assert hashed(path) == trained["reasoning"]["sha256"]
        reasoning.load_weights(str(path))
        predictions[f"reasoning_{steps}"] = selection(lambda x: step(native, reasoning(x)), head, norm, groups,
                                                       guard, f"test_reasoning_{steps}")
    lora = attach(native, LORA)
    path = options.output / "lora" / "weights.safetensors"
    assert hashed(path) == trained["lora"]["sha256"]
    lora.update(tree_unflatten(mx.load(str(path))))
    predictions["lora"] = selection(lambda x: step(lora, x), head, norm, groups, guard, "test_lora")
    primary = f"reasoning_{config['iterations']}"
    result = {"test_sha256": hashed(options.data / "test.jsonl"), "selected_primary": primary,
              "metrics": {arm: statistics(scores) for arm, scores in predictions.items()},
              "by_category": {arm: {kind: statistics([row for row in scores if row["category"] == kind])
                                     for kind in sorted({row["category"] for row in scores})}
                              for arm, scores in predictions.items()},
              "versus_base": paired(predictions["baseline"], predictions[primary]),
              "versus_matched_lora": paired(predictions["lora"], predictions[primary]),
              "rows": predictions, "ssd": progress, "memory": guard.check("test_complete", health=True)}
    atomic_json(options.output / "test.json", result)
    log(phase="test_complete", metrics=result["metrics"], versus_base=result["versus_base"],
        versus_matched_lora=result["versus_matched_lora"])
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--iterations", type=int, default=1)
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--learning-rate", type=float, default=2e-4)
    cli.add_argument("--evaluate", action="store_true")
    run(cli.parse_args())
