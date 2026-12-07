"""Fit three evidence heads on real frozen 27B activations from authored claims."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_unflatten

from benchmarks.v4_evidence_data import CLASSES
from model.evidence_v3 import EvidenceHead
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json
from model.train27 import snapshot
from model.training_v4 import prefix, source_span
from model.v4_prompts import prompt_tokens


class EvidenceAttention(nn.Module):
    def __init__(self, hidden, width=16):
        super().__init__()
        self.query = nn.Linear(hidden, width, bias=False)
        self.key = nn.Linear(hidden, width, bias=False)
        self.value = nn.Linear(hidden, width, bias=False)
        self.score = nn.Linear(2 * width, len(CLASSES))
        self.scale = width ** -.5

    def __call__(self, claims, sources):
        q = self.query(claims)
        k = self.key(sources)
        values = self.value(sources)
        weights = mx.softmax(mx.sum(k * q[:, None], axis=-1) * self.scale, axis=-1)
        evidence = mx.sum(weights[:, :, None] * values, axis=1)
        return self.score(mx.concatenate([q, evidence], axis=-1))


def encoded(tokenizer, rows):
    entries = []
    for row in rows:
        prompt = prompt_tokens(tokenizer, row)
        span = source_span(tokenizer, row, prompt)
        claim = tokenizer.encode("Утверждение для проверки: " + row["claim"], add_special_tokens=False)
        tokens = [*prompt, *claim]
        if len(tokens) > 896:
            raise ValueError(f"{row['id']} needs a longer evidence budget; source was not truncated")
        entries.append(row | {"tokens": tokens, "source_span": span})
    return entries


def pool(hidden, span, bins=12):
    first, end = span
    if end - first < bins:
        raise ValueError("Source is too short for the prescribed pooling")
    starts = [first + (end - first) * i // bins for i in range(bins + 1)]
    return mx.stack([hidden[0, lo:hi].mean(axis=0) for lo, hi in zip(starts[:-1], starts[1:], strict=True)])


def metrics(logits, labels, temperature=1.):
    scores = logits / temperature
    probs = mx.softmax(scores, axis=-1)
    confidence, predicted = mx.max(probs, axis=-1), mx.argmax(probs, axis=-1)
    counts = [[0] * len(CLASSES) for _ in CLASSES]
    truths, labels_observed, likelihood = labels.tolist(), predicted.tolist(), confidence.tolist()
    for expected, observed in zip(truths, labels_observed, strict=True):
        counts[expected][observed] += 1
    classes = {}
    for i, name in enumerate(CLASSES):
        actual, guessed = sum(counts[i]), sum(row[i] for row in counts)
        precision = counts[i][i] / guessed if guessed else 0.
        recall = counts[i][i] / actual if actual else 0.
        classes[name] = {"precision": precision, "recall": recall, "count": actual,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.}
    judgments = [(a == b, c) for a, b, c in zip(truths, labels_observed, likelihood, strict=True)]
    selective = {}
    for threshold in (.5, .65, .8):
        kept = [ok for ok, score in judgments if score >= threshold]
        selective[str(threshold)] = {"coverage": len(kept) / len(judgments),
                                     "accuracy": sum(kept) / len(kept) if kept else None}
    calibration = 0.
    for index in range(5):
        edge, upper = index / 5, (index + 1) / 5
        calibration += abs(sum(score - ok for ok, score in judgments
                               if edge <= score and (score < upper or index == 4))) / len(judgments)
    truth = mx.array([[float(i == label) for i in range(len(CLASSES))] for label in truths])
    return {"accuracy": sum(ok for ok, _ in judgments) / len(judgments),
            "macro_f1": sum(row["f1"] for row in classes.values()) / len(classes),
            "nll": nn.losses.cross_entropy(scores, labels, reduction="mean").item(),
            "brier": mx.mean(mx.sum((probs - truth)**2, axis=-1)).item(), "ece5": calibration,
            "selective": selective, "classes": classes, "confusion": counts}


def run(args):
    data = json.loads(args.data.read_text())
    train_groups = sorted(data["groups"]["train"])
    random.Random(862711).shuffle(train_groups)
    dev_group = train_groups.pop()
    args.output.mkdir(parents=True, exist_ok=True)
    guard = HostBudget(args.output)
    checkpoint = open_checkpoint(args.model)
    tok = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    # Holdout labels stay outside the training and selection arrays.
    train_rows = data["splits"]["train"]
    sets = {"train": [row for row in train_rows if row["source_family"] in train_groups],
            "dev": [row for row in train_rows if row["source_family"] == dev_group]}
    terminal = checkpoint.block(63)

    def features(groups, label):
        rows = encoded(tok, groups)
        states, io = prefix(checkpoint, rows, ActivationStore(args.output / label), guard)
        claims, sources = [], []
        for hidden, row in zip(states, rows, strict=True):
            current = step(terminal, hidden).astype(mx.float32)
            x = mx.fast.rms_norm(current[0, -1], None, 1e-6)
            y = mx.fast.rms_norm(pool(current, row["source_span"]), None, 1e-6)
            mx.eval(x, y)
            claims.append(x)
            sources.append(y)
            guard.check("v4_evidence_features")
        return (mx.stack(claims), mx.stack(sources), mx.array([CLASSES.index(row["label"]) for row in rows])), io

    x, fit_io = features(sets["train"] + sets["dev"], "fit")
    n = len(sets["train"])
    train, dev = tuple(a[:n] for a in x), tuple(a[n:] for a in x)
    width = train[0].shape[-1]

    def predict(model, candidates):
        claims, sources, _ = candidates
        return model(claims, sources) if isinstance(model, EvidenceAttention) else model(claims)

    def factory(name):
        return EvidenceAttention(width) if name == "attention" else EvidenceHead(width, 16 if name == "mlp" else 0)

    results = {}
    for name in ("linear", "mlp", "attention"):
        mx.random.seed(73212)
        head = factory(name)
        optimizer = optim.AdamW(learning_rate=3e-4, weight_decay=.03)
        grad = nn.value_and_grad(head, lambda net: nn.losses.cross_entropy(predict(net, train), train[2], reduction="mean"))
        best = (float("inf"), None)
        for epoch in range(48):
            _, gradient = grad(head)
            optimizer.update(head, gradient)
            mx.eval(head.trainable_parameters(), optimizer.state)
            if (epoch + 1) % 4 == 0:
                loss = nn.losses.cross_entropy(predict(head, dev), dev[2], reduction="mean").item()
                if loss < best[0]:
                    best = (loss, snapshot(head))
        head.update(tree_unflatten(best[1]))
        dev_logits = predict(head, dev)
        temperature = min((.75, 1., 1.5, 2.), key=lambda t: nn.losses.cross_entropy(
            dev_logits / t, dev[2], reduction="mean").item())
        path = args.output / f"{name}.safetensors"
        mx.save_safetensors(str(path), best[1])
        results[name] = {"dev": metrics(dev_logits, dev[2], temperature), "temperature": temperature,
                         "weights_sha256": sha256(path.read_bytes()).hexdigest()}
    selected = min(results, key=lambda name: results[name]["dev"]["nll"])
    atomic_json(args.output / "selected.json", {"name": selected, "dev_group": dev_group, "metrics": results})
    test, test_io = features(data["splits"]["test"], "test")
    for name, result in results.items():
        head = factory(name)
        head.load_weights(str(args.output / f"{name}.safetensors"))
        result["test"] = metrics(predict(head, test), test[2], result["temperature"])
    atomic_json(args.output / "result.json", {"heads": results, "selected": selected, "dev_group": dev_group,
                "train_groups": train_groups, "test_groups": data["groups"]["test"], "fit_io": fit_io,
                "test_io": test_io, "memory": guard.check("v4_evidence_complete", health=True)})
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for item in ("model", "data", "output"):
        cli.add_argument(item, type=Path)
    run(cli.parse_args())
