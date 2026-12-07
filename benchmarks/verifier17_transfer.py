"""Compare saved 1.7B quote verification on disjoint archival contradictions."""
import argparse
import gc
import json
from pathlib import Path
import random
from statistics import median
from time import monotonic

import mlx.core as mx
from mlx_lm.utils import load

from model.evidence_attention import choices, encode_evidence
from model.stream27 import StudioBudget


def score(root, adapter, rows, guard):
    started = monotonic()
    model, tokenizer = load(str(root), adapter_path=str(adapter) if adapter else None, trust_remote_code=False)
    options = mx.array([tokenizer.encode(label, add_special_tokens=False)[0] for label in ("А", "Б")])
    load_seconds = monotonic() - started
    results = []
    durations = []
    for row in rows:
        correct = []
        for candidates in [(row["quote"], row["reference"]["unsupported_text"]),
                           (row["reference"]["unsupported_text"], row["quote"])]:
            started = monotonic()
            tokens = encode_evidence(tokenizer, row["context"], candidates)
            if len(tokens) > 512:
                raise ValueError(f"{row['id']} needs {len(tokens)} verifier tokens")
            output = choices(model, mx.array([tokens]), mx.array([len(tokens) - 1]), options)
            selected = candidates[mx.argmax(output[0]).item()]
            correct.append(selected == row["quote"] and selected in row["context"])
            durations.append(monotonic() - started)
        results.append(correct)
        guard.check("verifier17_transfer")
    return {
        "decisions": len(durations), "literal_correct": sum(sum(pair) for pair in results),
        "both_orders_correct": sum(all(pair) for pair in results), "documents": len(rows),
        "load_seconds": round(load_seconds, 3), "decision_median_seconds": round(median(durations), 3),
    }


def run(args):
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line]
    chosen = random.Random(4719).sample(rows, 16)
    guard = StudioBudget(3072, 128)
    guard.check("verifier17_setup")
    base = score(args.model, None, chosen, guard)
    gc.collect()
    mx.clear_cache()
    trained = score(args.model, args.adapter, chosen, guard)
    payload = {"base": base, "verifier": trained, "seed": 4719,
               "documents": [row["id"] for row in chosen], "memory": guard.check("verifier17_done")}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "adapter", "data", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
