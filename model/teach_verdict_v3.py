"""Correct the learned residual's verdict omission on balanced dates within one act."""
import argparse
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import random
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map, tree_unflatten

from benchmarks.counterfactual_dates_v3 import compare, measure, new_cases
from model.reasoning_v3 import LegalReasoningBlock
from model.stream27 import load_tokenizer, log, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json, spilled_prefix
from model.train27 import attach, prompt_tokens, snapshot
from model.train_reasoning_v3 import LORA, load_split


ASK = {
    "commencement": "По приведённой норме действовал ли акт на дату события?",
    "deferred": "Действовали ли прямо перечисленные в исключении положения на дату события по приведённой норме?",
    "retroactive": "Охватывает ли оговорка возникшее в эту дату правоотношение?",
}


def training_pairs(rows):
    examples = []
    for row in rows:
        category = row["category"]
        if category not in ASK:
            continue
        boundary = date.fromisoformat(row["reference"]["boundary"])
        for offset in (-1, 1):
            year, month = divmod(boundary.year * 12 + boundary.month - 1 + offset, 12)
            event_date = date(year, month + 1, 15)
            scenario = "Правоотношение возникло" if category == "retroactive" else "Событие произошло"
            examples.append({
                "id": row["id"], "source": row["url"], "context": row["context"],
                "boundary": boundary.isoformat(), "event": event_date.isoformat(),
                "expected": "нет" if offset == -1 else "да",
                "question": f"{scenario} {event_date:%d.%m.%Y}. {ASK[category]} Напиши только одно слово — «Да» или «Нет».",
            })
    return examples


def run(args):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    guard = HostBudget(args.output)
    checkpoint = open_checkpoint(args.model)
    previous = json.loads((args.origin / "training.json").read_text())
    cfg = previous["identity"]
    assert cfg["model"] == checkpoint.fingerprint
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    expected_ids = {}
    for word in ("Да", "Нет"):
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"{word} is not a one-token binary verdict")
        expected_ids[word.casefold()] = encoded[0]
    source = {part: training_pairs(load_split(args.data, part)) for part in ("train", "dev")}
    packed = [row | {"part": key, "tokens": prompt_tokens(tokenizer, row)}
              for key, docs in source.items() for row in docs]
    hidden, memory = spilled_prefix(checkpoint, packed, 63, ActivationStore(args.output / "train-ssd"), guard)
    datasets = {part: [(row, h) for row, h in zip(packed, hidden, strict=True) if row["part"] == part]
                for part in source}
    native = checkpoint.block(63)
    head_norm, head = checkpoint.norm_and_head()
    learned = LegalReasoningBlock(checkpoint.args.hidden_size, cfg["width"], cfg["iterations"])
    residual_file = args.origin / "reasoning" / "weights.safetensors"
    assert sha256(residual_file.read_bytes()).hexdigest() == previous["reasoning"]["sha256"]
    learned.load_weights(str(residual_file))

    def logits(states, transform=None):
        x = transform(states) if transform is not None else states
        return head(head_norm(step(native, x)[:, -1]))[0].astype(mx.float32)

    def summarize(items, model=None):
        examples = []
        ce = []
        for row, states in items:
            scores = logits(states, model)
            prediction = mx.argmax(scores).item()
            text = tokenizer.decode([prediction]).strip().casefold()
            examples.append({k: row[k] for k in ("id", "boundary", "event", "expected")}
                            | {"predicted": text, "token": prediction})
            ce.append(nn.losses.cross_entropy(scores, mx.array(expected_ids[row["expected"]])).item())
        counts, groups = measure(examples)
        return counts | {"first_token_nll": sum(ce) / len(ce)}, groups, examples

    before_dev, _, _ = summarize(datasets["dev"], learned)
    initial = snapshot(learned)
    optimizer = optim.AdamW(learning_rate=1e-4)

    def loss(model, row, hidden):
        return nn.losses.cross_entropy(logits(hidden, model), mx.array(expected_ids[row["expected"]]))

    gradient = nn.value_and_grad(learned, loss)
    best = ((before_dev["both_dates_correct"], -before_dev["first_token_nll"]), initial, 0)
    rng = random.Random(98112)
    for epoch in range(1, 3):
        order = list(datasets["train"])
        rng.shuffle(order)
        for start in range(0, len(order), 4):
            batch = order[start:start + 4]
            collected = []
            for row, states in batch:
                loss_value, values = gradient(learned, row, states)
                mx.eval(loss_value, values)
                guard.check("verdict_gradient")
                collected.append(values)
            mean = tree_map(lambda *values: sum(values) / len(values), *collected)
            values, magnitude = optim.clip_grad_norm(mean, 1.)
            optimizer.update(learned, values)
            mx.eval(learned.parameters(), optimizer.state, magnitude)
        after_dev, _, _ = summarize(datasets["dev"], learned)
        score = (after_dev["both_dates_correct"], -after_dev["first_token_nll"])
        if score > best[0]:
            best = (score, snapshot(learned), epoch)
        log(phase="verdict_development", epoch=epoch, **after_dev, memory=guard.check("verdict_dev", health=True))
    weights = args.output / "weights.safetensors"
    mx.save_safetensors(str(weights), best[1])
    learned.load_weights(str(weights))
    dev_after, _, _ = summarize(datasets["dev"], learned)
    assert (dev_after["both_dates_correct"], -dev_after["first_token_nll"]) == best[0]
    initial_metrics = {"base": cfg["model"], "selected_epoch": best[2], "before_dev": before_dev,
                       "after_dev": dev_after, "training_documents": len(source["train"]) // 2,
                       "training_scenarios": len(source["train"]), "parameters_changed": sum(
                           (best[1][name] != value).sum().item() for name, value in initial.items()),
                       "sha256": sha256(weights.read_bytes()).hexdigest(), "train_ssd": memory}
    atomic_json(args.output / "training.json", initial_metrics)
    # Choose only different archival documents after the dev-selected point is fixed.
    earlier = json.loads(args.earlier_test.read_text())
    excluded = set(earlier["excluded_original_V2_replay_families"]) | {
        row["id"] for row in earlier["responses"]["baseline"]
    }
    test = new_cases(args.source, excluded, 12)
    inputs = [row | {"tokens": prompt_tokens(tokenizer, row)} for row in test]
    test_h, _ = spilled_prefix(checkpoint, inputs, 63, ActivationStore(args.output / "test-ssd"), guard)
    items = list(zip(test, test_h, strict=True))
    old = LegalReasoningBlock(checkpoint.args.hidden_size, cfg["width"], cfg["iterations"])
    old.load_weights(str(residual_file))
    results = {"baseline": summarize(items), "old_reasoning": summarize(items, old),
               "verdict_reasoning": summarize(items, learned)}
    lora = attach(native, LORA)
    path = args.origin / "lora" / "weights.safetensors"
    assert sha256(path.read_bytes()).hexdigest() == previous["lora"]["sha256"]
    lora.update(tree_unflatten(mx.load(str(path))))
    results["lora"] = summarize(items)
    measured = {key: values[0] for key, values in results.items()}
    payload = {"training": initial_metrics, "metrics": measured, "rows": {key: values[2] for key, values in results.items()},
               "versus_old": compare(results["old_reasoning"][1], results["verdict_reasoning"][1]),
               "versus_lora": compare(results["lora"][1], results["verdict_reasoning"][1]),
               "seconds": round(monotonic() - started, 2), "memory": guard.check("verdict_done", health=True)}
    atomic_json(args.output / "result.json", payload)
    log(phase="verdict_complete", metrics=measured, versus_old=payload["versus_old"], versus_lora=payload["versus_lora"])
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "data", "origin", "source", "earlier_test", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
