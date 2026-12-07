"""Check whether QLoRA can safely extend to the last two full-attention layers."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map, tree_unflatten

from model.stream27 import StudioBudget, load_tokenizer, log, open_checkpoint, step, stream_prefix
from model.train27 import attach, case_tokens, objective, records, snapshot


START = 59
END = 63
PREFIX = "language_model.model.layers."


class Tail(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks

    def __call__(self, values):
        for block in self.blocks:
            values = step(block, values)
        return values


def local_name(indexed):
    layer, name = indexed.removeprefix(PREFIX).split(".", 1)
    return f"blocks.{int(layer) - START}.{name}"


def native_name(local):
    _, index, name = local.split(".", 2)
    return f"{PREFIX}{START + int(index)}.{name}"


def run(args):
    started = monotonic()
    config = json.loads(args.config.read_text())
    guard = StudioBudget(config["peak_mib"], config["max_swap_growth_mib"])
    args.output.mkdir(parents=True, exist_ok=False)
    mx.random.seed(config["seed"])
    point = json.loads((args.adapter / "result.json").read_text())
    previous = args.adapter / "adapters.safetensors"
    assert sha256(previous.read_bytes()).hexdigest() == point["checkpoint_sha256"]
    checkpoint = open_checkpoint(args.model)
    assert checkpoint.fingerprint == point["actual_base"]["configuration_and_index_sha256"]
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    train = records(args.data / "train.jsonl")[:config["gradient_accumulation"]]
    dev = records(args.data / "dev.jsonl")[:3]
    inputs = case_tokens(tokenizer, {"train": train, "dev": dev}, config["max_sequence_tokens"])
    log(phase="setup", layers=[START, END], pairs={"train": len(train), "dev": len(dev)},
        memory=guard.check("expand_setup", health=True))
    hidden = stream_prefix(checkpoint, inputs, START, guard)
    examples = {"train": {}, "dev": {}}
    for row, values in zip(inputs, hidden, strict=True):
        examples[row["arm"]].setdefault(row["id"], {})[row["label"]] = (row, values)

    tail = Tail([checkpoint.block(i) for i in range(START, END + 1)])
    for index in (0, END - START):
        attach(tail.blocks[index], config["lora"])
    tail.update(tree_unflatten([(local_name(key), value) for key, value in mx.load(str(previous)).items()]))
    norm, output = checkpoint.norm_and_head()
    original = snapshot(tail)
    assert len(original) == 8
    assert all(key.startswith(("blocks.0.", "blocks.4.")) and key.endswith((".lora_a", ".lora_b"))
               for key in original)
    guard.check("expand_allocated", health=True)

    trainable = tail.blocks[0] if args.local_objective else tail

    def forward(parameters, values):
        trainable.update(parameters)
        if args.local_objective:
            return step(trainable, values)
        return trainable(values)

    checkpointing = mx.checkpoint(forward)

    def loss(model, row, values):
        state = checkpointing(model.trainable_parameters(), values)
        return objective(output, norm, state, row)

    def validation():
        tail.eval()
        scores = []
        for pair in examples["dev"].values():
            left = []
            for label in (1, 0):
                row, values = pair[label]
                left.append(objective(output, norm, tail(values), row).item())
                guard.check("expand_validation")
            scores.append(left)
        return scores

    baseline = validation()
    optimizer = optim.AdamW(learning_rate=config["learning_rate"], weight_decay=.01)
    gradient = nn.value_and_grad(trainable, loss)
    accumulated = None
    tail.train()
    for index, pair in enumerate(examples["train"].values(), 1):
        gold_loss, gold_gradient = gradient(trainable, *pair[1])
        mx.eval(gold_loss, gold_gradient)
        guard.check("expand_gold_gradient")
        foil_loss, foil_gradient = gradient(trainable, *pair[0])
        mx.eval(foil_loss, foil_gradient)
        guard.check("expand_foil_gradient")
        # Gradient of NLL(gold) + 0.5 * softplus(NLL(gold) - NLL(foil) + 0.25).
        factor = .5 * mx.sigmoid(gold_loss - foil_loss + .25)
        combined = tree_map(lambda gold, foil: (1 + factor) * gold - factor * foil, gold_gradient, foil_gradient)
        accumulated = combined if accumulated is None else tree_map(mx.add, accumulated, combined)
        mx.eval(accumulated)
        losses = [gold_loss.item(), foil_loss.item()]
        if not all(map(math.isfinite, losses)):
            raise RuntimeError(f"Nonfinite preference loss on pair {index}")
        log(phase="preference_pair", pair=index, losses_gold_then_foil=losses,
            memory=guard.check("expand_accumulated"))
    averaged = tree_map(lambda g: g / len(examples["train"]), accumulated)
    clipped, magnitude = optim.clip_grad_norm(averaged, 1.)
    optimizer.update(trainable, clipped)
    mx.eval(trainable.trainable_parameters(), optimizer.state, magnitude)
    if not math.isfinite(magnitude.item()):
        raise RuntimeError("Nonfinite preference gradient")
    updated = snapshot(tail)
    changed = {str(layer): sum((updated[key] != value).sum().item() for key, value in original.items()
                               if key.startswith(f"blocks.{layer - START}."))
               for layer in (START, END)}
    expected_last_layer_update = not args.local_objective
    if not changed[str(START)] or bool(changed[str(END)]) != expected_last_layer_update:
        raise RuntimeError(f"No effective scope expansion: {changed}")
    path = args.output / "adapters.safetensors"
    mx.save_safetensors(str(path), {native_name(key): value for key, value in updated.items()})
    (args.output / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": END - START + 1, "lora_parameters": config["lora"],
    }, indent=2) + "\n")
    after = validation()
    tail.update(tree_unflatten([(local_name(key), value) for key, value in mx.load(str(path)).items()]))
    assert validation() == after
    payload = {"layers": [START, END], "train_pairs": len(train), "dev_pairs": len(dev), "optimizer_updates": 1,
               "scope": "local LM projection at layer 59" if args.local_objective else "end-to-end suffix",
               "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
               "base_fingerprint": checkpoint.fingerprint, "initialized_from_sha256": point["checkpoint_sha256"],
               "stored_adapter_parameters": sum(value.size for value in original.values()), "changed": changed,
               "dev_before_gold_then_foil": baseline, "dev_after_gold_then_foil": after,
               "saved_and_reloaded": True, "seconds": round(monotonic() - started, 2),
               "memory": guard.check("expand_finished", health=True)}
    (args.output / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    log(phase="complete", **payload)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "adapter", "data", "config", "output"):
        cli.add_argument(name, type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--local-objective", dest="local_objective", action="store_true")
    mode.add_argument("--end-to-end", dest="local_objective", action="store_false")
    cli.set_defaults(local_objective=True)
    run(cli.parse_args())
