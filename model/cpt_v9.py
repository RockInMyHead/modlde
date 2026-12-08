"""One real next-token CPT-A update and held-out reload check."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic

import mlx.core as mx
import mlx.nn as nn

from model.expand_stream_v3 import case_gradient, configure, forward_case
from model.stream27 import load_tokenizer, open_checkpoint
from model.stream_engine import ActivationStore, HostBudget, atomic_json, spilled_prefix
from model.train27 import snapshot


def loss(head, norm, hidden, row):
    labels = row["labels"]
    terms = []
    for offset in range(0, len(labels), 8):
        chunk = labels[offset:offset + 8]
        features = norm(hidden[:, offset:offset + len(chunk)]).squeeze(0)
        terms.append(nn.losses.cross_entropy(head(features).astype(mx.float32),
                                            mx.array(chunk), reduction="sum"))
    return sum(terms) / len(labels)


def inputs(path, tokenizer, count):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 2 or rows[0]["family"] == rows[1]["family"]:
        raise ValueError("Require one train document and a distinct held document")
    output = []
    for row in rows:
        digest = sha256(row["text"].encode()).hexdigest()
        if digest != row["text_sha256"]:
            raise ValueError(f"Unverified text for {row['id']}")
        ids = tokenizer.encode(row["text"], add_special_tokens=False)[:count + 1]
        if len(ids) != count + 1:
            raise ValueError(f"Too few tokens for {row['id']}")
        output.append({"id": row["id"], "tokens": ids[:-1], "labels": ids[1:]})
    return output


def main(args):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    guard = HostBudget(args.output)
    mx.random.seed(719239)
    checkpoint = open_checkpoint(args.model)
    try:
        run(checkpoint, guard, args, started)
    finally:
        if hasattr(checkpoint, "close"):
            checkpoint.close()


def run(checkpoint, guard, args, started):
    train, dev = rows = inputs(args.documents, load_tokenizer(checkpoint.root, {"trust_remote_code": False}),
                              args.tokens)
    indices = list(range(56, 64))
    modes = dict.fromkeys(indices, "attention")
    hidden, disk = spilled_prefix(checkpoint, rows, indices[0], ActivationStore(args.output / "prefix"), guard)
    norm, head = checkpoint.norm_and_head()
    original = {i: snapshot(configure(checkpoint.block(i), args.rank, modes[i])) for i in indices}
    mx.clear_cache()
    validation = ActivationStore(args.output / "validation")

    def evaluate(params):
        return loss(head, norm, forward_case(checkpoint, params, modes, indices,
                                             hidden[1], validation, args, guard), dev).item()

    before = evaluate(original)
    train_loss, grads = case_gradient(checkpoint, original, modes, indices, train, hidden[0], norm, head,
                                      args.output / "step", args, guard, loss=loss)
    updated = {}
    changed = {}
    for i, params in original.items():
        gradients = grads.read(i)
        magnitude = mx.sqrt(sum((g.astype(mx.float32)**2).sum() for g in gradients)).item()
        if not math.isfinite(magnitude) or not magnitude:
            raise ValueError(f"No finite nonzero gradient in block {i}")
        updated[i] = {key: value - .01 * g / max(1, magnitude)
                      for (key, value), g in zip(params.items(), gradients, strict=True)}
        changed[i] = sum((value != params[key]).sum().item() for key, value in updated[i].items())
    if not all(changed.values()):
        raise ValueError("At least one block did not update")
    after = evaluate(updated)
    target = args.output / "weights.safetensors"
    mx.save_safetensors(str(target), {f"{i}.{key}": v for i, p in updated.items() for key, v in p.items()})
    restored = {i: {} for i in indices}
    for path, v in mx.load(str(target)).items():
        i, key = path.split(".", 1)
        restored[int(i)][key] = v
    if after != evaluate(restored):
        raise ValueError("Reloaded weights changed held loss")
    atomic_json(args.output / "result.json", {
        "train_tokens": args.tokens, "validation_tokens": args.tokens, "optimizer_steps": 1,
        "train_id": train["id"], "dev_id": dev["id"], "changed_parameters": changed,
        "train_nll": train_loss, "held_nll_before": before, "held_nll_after": after,
        "reload_verified": True, "checkpoint_sha256": sha256(target.read_bytes()).hexdigest(),
        "memory": guard.check("cpt_complete", health=True), "seconds": monotonic() - started, "ssd": disk,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "documents", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--tokens", type=int, choices=(24, 48, 96), default=48)
    cli.set_defaults(rank=8, chunk=4)
    main(cli.parse_args())
