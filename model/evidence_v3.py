"""Learn evidence classes and pair ranks on actual internal 27B representations."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_unflatten

from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json, pinned_inputs
from model.train27 import case_tokens, snapshot
from model.train_reasoning_v3 import load_split


CLASSES = ("SUPPORTED", "PARTIALLY_SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")


class EvidenceHead(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.net = (nn.Sequential(nn.Linear(width, intermediate), nn.GELU(), nn.Linear(intermediate, len(CLASSES)))
                    if intermediate else nn.Linear(width, len(CLASSES)))

    def __call__(self, states):
        return self.net(states)


def stored_features(block, tokenizer, root, inputs, checkpoint_id, task_rows, guard):
    store = ActivationStore(root)
    progress = json.loads((root / "progress.json").read_text())
    if progress["identity"] != pinned_inputs(inputs, checkpoint_id) or progress["boundary"] != 63:
        raise ValueError("Evidence features do not match frozen 27B cache")
    partitions = {}
    for row, h in zip(inputs, store.read(63), strict=True):
        last = step(block, h)
        task = task_rows[row["id"]]
        pair = partitions.setdefault(row["arm"], {})
        data = pair.setdefault(row["id"], {})
        if row["label"]:
            positions = [(0, h.shape[1] - 1)]
            without_cite = task["target"].split("\n", 1)[0]
            body_ids = tokenizer.encode(without_cite, add_special_tokens=False)
            if tokenizer.decode(row["labels"][:len(body_ids)]) != without_cite:
                raise ValueError("Incomplete-answer boundary splits an input token")
            positions.append((1, row["first"] + len(body_ids)))
        else:
            is_unresolved = (task["category"] == "publication_unknown"
                             and not task["reference"]["publication_date_present"])
            positions = [(3 if is_unresolved else 2, h.shape[1] - 1)]
        for label, index in positions:
            # Normalize each layer independently before concatenation for the multi-layer experiment.
            hidden = [mx.fast.rms_norm(x[0, index].astype(mx.float32), None, 1e-6) for x in (h, last)]
            mx.eval(hidden)
            data[label] = hidden
        guard.check("evidence_feature")
    return partitions


def as_arrays(cases, multi):
    vectors, classes, positives, hard = [], [], [], []
    for data in cases.values():
        start = len(vectors)
        for label in sorted(data):
            low, final = data[label]
            vectors.append(mx.concatenate([low, final]) if multi else final)
            classes.append(label)
        positives.append(start)
        hard.append([start + 1, start + 2])
    counts = Counter(classes)
    weight = [len(classes) / (len(CLASSES) * counts[label]) for label in classes]
    return mx.stack(vectors), mx.array(classes), mx.array(weight), mx.array(positives), mx.array(hard)


def support(logits):
    return logits[:, 0] - mx.logsumexp(logits[:, 1:], axis=-1)


def classifier_metrics(logits, labels, correct_indexes, alternatives, temp=1.0):
    calibrated = logits / temp
    probs = mx.softmax(calibrated, axis=-1)
    predicted = mx.argmax(probs, axis=-1)
    nll = nn.losses.cross_entropy(calibrated, labels, reduction="mean").item()
    actual, guesses, confidence = labels.tolist(), predicted.tolist(), mx.max(probs, axis=-1).tolist()
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    for expected, observed in zip(actual, guesses, strict=True):
        matrix[expected][observed] += 1
    calibration = 0.0
    for edge in (0.0, .2, .4, .6, .8):
        subset = [(score, int(a == b)) for score, a, b in zip(confidence, actual, guesses, strict=True)
                  if edge <= score and (score < edge + .2 or edge == .8)]
        calibration += abs(sum(score - ok for score, ok in subset)) / len(actual)
    strengths = support(calibrated)
    paired = ((strengths[correct_indexes] > strengths[alternatives[:, 1]]).sum().item())
    return {"correct": sum(a == b for a, b in zip(actual, guesses)), "total": len(actual), "loss": nll,
            "ece5": calibration, "supported_vs_negative": paired, "pairs": correct_indexes.size, "confusion": matrix}


def run(args):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    guard = HostBudget(args.output)
    checkpoint = open_checkpoint(args.model)
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    native = checkpoint.block(63)
    train_dev = {part: load_split(args.data, part) for part in ("train", "dev")}
    train = stored_features(native, tokenizer, args.reasoning / "train-ssd", case_tokens(tokenizer, train_dev, 384),
                            checkpoint.fingerprint, {row["id"]: row for cases in train_dev.values() for row in cases}, guard)
    result = {}
    # Fit and lock each candidate on train/dev before opening held-out features.
    for multi in (False, True):
        x, y, weights, correct, alternatives = as_arrays(train["train"], multi)
        dx, dy, _, good, negative = as_arrays(train["dev"], multi)
        for intermediate in (0, 32):
            key = f"{'multiple_layers' if multi else 'last_layer'}_{'mlp32' if intermediate else 'linear'}"
            mx.random.seed(611)
            evidence = EvidenceHead(x.shape[-1], intermediate)
            optimizer = optim.AdamW(learning_rate=3e-4)

            def loss(model):
                logits = model(x)
                classification = (nn.losses.cross_entropy(logits, y, reduction="none") * weights).mean()
                scalar = support(logits)
                margin = (nn.softplus(mx.max(scalar[alternatives], axis=1) - scalar[correct] + .2)).mean()
                return classification + .5 * margin

            gradient = nn.value_and_grad(evidence, loss)
            best = (float("inf"), {})
            for epoch in range(60):
                value, gradients = gradient(evidence)
                optimizer.update(evidence, gradients)
                mx.eval(value, evidence.parameters(), optimizer.state)
                if (epoch + 1) % 10 == 0:
                    loss_dev = nn.losses.cross_entropy(evidence(dx), dy, reduction="mean").item()
                    guard.check("evidence_train")
                    if loss_dev < best[0]:
                        best = (loss_dev, snapshot(evidence))
            evidence.update(tree_unflatten(best[1]))
            dev_logits = evidence(dx)
            temps = (.5, .75, 1.0, 1.5, 2.0, 3.0)
            temperature = min(temps, key=lambda t: nn.losses.cross_entropy(dev_logits / t, dy, reduction="mean").item())
            path = args.output / f"{key}.safetensors"
            mx.save_safetensors(str(path), best[1])
            result[key] = {"multilayer": multi, "bottleneck": intermediate, "temperature": temperature,
                           "parameters": sum(t.size for t in best[1].values()), "sha256": sha256(path.read_bytes()).hexdigest(),
                           "dev": classifier_metrics(dev_logits, dy, good, negative, temperature)}
    primary = min(result, key=lambda key: result[key]["dev"]["loss"])
    atomic_json(args.output / "selected.json", {"primary": primary, "configurations": result})
    test = load_split(args.data, "test")
    test_features = stored_features(native, tokenizer, args.reasoning / "test-ssd", case_tokens(tokenizer, {"test": test}, 384),
                                    checkpoint.fingerprint, {row["id"]: row for row in test}, guard)["test"]
    for key, entry in result.items():
        test_x, tests, _, correct, alternatives = as_arrays(test_features, entry["multilayer"])
        restored = EvidenceHead(test_x.shape[-1], entry["bottleneck"])
        restored.load_weights(str(args.output / f"{key}.safetensors"))
        raw = restored(test_x)
        entry["test"] = classifier_metrics(raw, tests, correct, alternatives, entry["temperature"])
        entry["test_uncalibrated"] = classifier_metrics(raw, tests, correct, alternatives)
    payload = {"primary": primary, "classes": list(CLASSES), "configurations": result,
               "seconds": round(monotonic() - started, 2), "memory": guard.check("evidence_done", health=True),
               "dataset_limit": "only publication-without-date foils represent the insufficient-evidence class"}
    atomic_json(args.output / "result.json", payload)
    print(json.dumps(payload, ensure_ascii=False))
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "data", "reasoning", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
