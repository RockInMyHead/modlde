"""Greedy one-word verdict on both date variants of unseen law families."""
import argparse
from datetime import date
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import mlx.core as mx
from mlx.utils import tree_unflatten

from model.reasoning_v3 import LegalReasoningBlock
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json, spilled_prefix
from model.train27 import attach, prompt_tokens, records
from model.train_reasoning_v3 import LORA


def new_cases(source, excluded, count, indirect=False):
    eligible = sorted((row for row in records(source) if row["id"] not in excluded), key=lambda row: row["id"])
    rng = random.Random(39682)
    chosen = rng.sample(eligible, count)
    result = []
    for row in chosen:
        boundary = date.fromisoformat(row["reference"]["effective_from"])
        for offset in (-1, 1):
            year, month = divmod(boundary.year * 12 + boundary.month - 1 + offset, 12)
            event = date(year, month + 1, 15)
            instruction = "Напиши только одно слово." if indirect else "Напиши только одно слово — «Да» или «Нет»."
            question = (f"Событие произошло {event:%d.%m.%Y}. По приведённой норме действовал ли акт на дату "
                        f"события? {instruction}")
            result.append({"id": row["id"], "source": row["url"], "context": row["quote"], "question": question,
                           "event": event.isoformat(), "boundary": boundary.isoformat(),
                           "expected": "да" if offset == 1 else "нет"})
    rng.shuffle(result)
    return result


def measure(records):
    families = {}
    for row in records:
        families.setdefault(row["id"], []).append(row["predicted"] == row["expected"])
    return {"correct_verdicts": sum(sum(values) for values in families.values()), "verdicts": len(records),
            "both_dates_correct": sum(all(values) for values in families.values()), "families": len(families),
            "other_tokens": sum(row["predicted"] not in ("да", "нет") for row in records)}, {
                doc: all(values) for doc, values in families.items()
            }


def compare(a, b):
    deltas = [int(b[key]) - int(reference) for key, reference in a.items()]
    flips = sum(value != 0 for value in deltas)
    threshold = min(deltas.count(1), deltas.count(-1))
    p = min(1.0, 2 * sum(math.comb(flips, n) for n in range(threshold + 1)) / 2**flips)
    return {"gained_families": deltas.count(1), "lost_families": deltas.count(-1), "exact_mcnemar_p": p}


def run(args):
    guard = HostBudget(args.output.parent)
    checkpoint = open_checkpoint(args.model)
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    proof = json.loads((args.adapter / "training.json").read_text())
    assert proof["identity"]["model"] == checkpoint.fingerprint
    original_exclusions = {row["id"] for row in json.loads(args.earlier_test.read_text())["items"]}
    exclusions = set(original_exclusions)
    if args.earlier_benchmark:
        exclusions.update(row["id"] for row in json.loads(args.earlier_benchmark.read_text())["responses"]["baseline"])
    if args.verdict_fix:
        corrected = json.loads((args.verdict_fix / "result.json").read_text())
        exclusions.update(row["id"] for row in corrected["rows"]["baseline"])
    chosen = new_cases(args.source, exclusions, args.families, args.indirect)
    for row in chosen:
        row["tokens"] = prompt_tokens(tokenizer, row)
    prefix, progress = spilled_prefix(checkpoint, chosen, 63, ActivationStore(args.scratch), guard)
    norm, output = checkpoint.norm_and_head()
    native = checkpoint.block(63)
    digest = lambda path: sha256(path.read_bytes()).hexdigest()

    def predicts(evaluate):
        examples = []
        for row, hidden in zip(chosen, prefix, strict=True):
            prediction = mx.argmax(output(norm(evaluate(hidden)[:, -1]))[0]).item()
            text = tokenizer.decode([prediction])
            examples.append({k: row[k] for k in ("id", "source", "expected", "event", "boundary")}
                            | {"token": prediction, "answer": text, "predicted": text.strip().casefold()})
            guard.check("paired_verdict")
        return examples

    compared = {"baseline": predicts(lambda h: step(native, h))}
    cfg = proof["identity"]
    reasoning = LegalReasoningBlock(checkpoint.args.hidden_size, cfg["width"], cfg["iterations"])
    path = args.adapter / "reasoning" / "weights.safetensors"
    assert digest(path) == proof["reasoning"]["sha256"]
    reasoning.load_weights(str(path))
    compared["reasoning"] = predicts(lambda h: step(native, reasoning(h)))
    if args.verdict_fix:
        path = args.verdict_fix / "weights.safetensors"
        assert digest(path) == corrected["training"]["sha256"]
        reasoning.load_weights(str(path))
        compared["verdict_fix"] = predicts(lambda h: step(native, reasoning(h)))
    lora = attach(native, LORA)
    path = args.adapter / "lora" / "weights.safetensors"
    assert digest(path) == proof["lora"]["sha256"]
    lora.update(tree_unflatten(mx.load(str(path))))
    compared["lora"] = predicts(lambda h: step(lora, h))
    metrics = {arm: measure(cases) for arm, cases in compared.items()}
    result = {"scope": "unconstrained first token on one-word temporal verdict requests", "seed": 39682,
              "answer_words_spelled_out_in_prompt": not args.indirect,
              "excluded_original_V2_replay_families": sorted(original_exclusions),
              "excluded_all_earlier_families": sorted(exclusions),
              "metrics": {arm: metric[0] for arm, metric in metrics.items()},
              "reasoning_vs_base": compare(metrics["baseline"][1], metrics["reasoning"][1]),
              "reasoning_vs_lora": compare(metrics["lora"][1], metrics["reasoning"][1]),
              "responses": compared, "ssd": progress, "memory": guard.check("paired_verdict_complete", health=True)}
    if args.verdict_fix:
        result["verdict_fix_vs_old"] = compare(metrics["reasoning"][1], metrics["verdict_fix"][1])
        result["verdict_fix_vs_lora"] = compare(metrics["lora"][1], metrics["verdict_fix"][1])
    atomic_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "responses"}, ensure_ascii=False))
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "adapter", "source", "earlier_test", "scratch", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--families", type=int, default=12)
    cli.add_argument("--earlier-benchmark", type=Path)
    cli.add_argument("--verdict-fix", type=Path)
    cli.add_argument("--indirect", action="store_true")
    run(cli.parse_args())
