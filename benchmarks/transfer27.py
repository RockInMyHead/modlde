"""Blind transfer check of the saved 27B and evidence head on novel document families."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_unflatten

from benchmarks.build_evidence import mutation
from model.stream27 import StudioBudget, load_tokenizer, log, open_checkpoint, stream_prefix
from model.train27 import LegalEvidenceHead, attach, case_tokens, evaluate, records, statistics


def cases(root, expanded):
    rng = random.Random(331408)
    selected = []
    for path in (
        root / "analysis_extension.jsonl",
        root / "free_quote.jsonl",
        expanded / "contradiction.jsonl",
        expanded / "insufficiency.jsonl",
        expanded / "original_commencement.jsonl",
    ):
        population = records(path)
        if path.stem == "free_quote":
            population = [row for row in population if mutation(row["quote"])]
        for row in rng.sample(population, 8):
            category = row["category"]
            if category == "free_quote":
                foil = row["target"].replace(row["quote"], mutation(row["quote"])[1])
                row = row | {"foil": foil}
            elif category == "contradiction":
                gold = "Утверждение соответствует выдержке в варианте " + row["reference"]["supported"] + ". "
                wrong = "Б" if row["reference"]["supported"] == "А" else "А"
                row = row | {"target": gold + row["quote"],
                             "foil": "Утверждение соответствует выдержке в варианте " + wrong + ". " + row["reference"]["unsupported_text"]}
            elif category == "insufficiency":
                row = row | {
                    "target": "Выдержки недостаточно. Нужны дата события, дата вступления акта в силу и редакция на дату события.",
                    "foil": "Выдержки достаточно. Дату события, дату вступления акта в силу и редакцию на дату события уточнять не нужно.",
                }
            elif category == "original_commencement":
                effective = row["reference"]["effective_from"]
                truth = row["reference"]["in_force_by_event_under_quoted_clause"]
                conclusions = {True: "Да, акт уже вступил в силу.", False: "Нет, акт ещё не вступил в силу."}
                suffix = " Дата вступления согласно приведённой норме — " + effective + "."
                row = row | {"target": conclusions[truth] + suffix, "foil": conclusions[not truth] + suffix}
            if row["target"] == row["foil"]:
                raise ValueError(f"No foil for {row['id']}")
            selected.append(row)
    return selected


def by_category(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    return {key: statistics(value) for key, value in groups.items()}


def evidence_statistics(model, rows):
    features = mx.stack([row["feature"] for row in rows])
    logits = model(features).tolist()
    by_id = defaultdict(dict)
    by_category = defaultdict(lambda: {"correct": 0, "examples": 0})
    for row, score in zip(rows, logits, strict=True):
        by_id[row["id"]][row["label"]] = score
        group = by_category[row["category"]]
        group["examples"] += 1
        group["correct"] += int((score >= 0) == bool(row["label"]))
    return {"correct": sum(group["correct"] for group in by_category.values()), "examples": len(rows),
            "ranked_correct": sum(pair[1] > pair[0] for pair in by_id.values()), "pairs": len(by_id),
            "by_category": dict(by_category)}


def run(args):
    started = monotonic()
    settings = json.loads(args.config.read_text())
    guard = StudioBudget(settings["peak_mib"], settings["max_swap_growth_mib"])
    mx.random.seed(331408)
    result = json.loads((args.adapter / "result.json").read_text())
    adapter_file = args.adapter / "adapters.safetensors"
    evidence_file = args.adapter / "legal-evidence-head.safetensors"
    assert sha256(adapter_file.read_bytes()).hexdigest() == result["checkpoint_sha256"]
    assert sha256(evidence_file.read_bytes()).hexdigest() == result["evidence_head"]["sha256"]
    chosen = cases(args.test, args.expanded)
    checkpoint = open_checkpoint(args.model)
    assert checkpoint.fingerprint == result["actual_base"]["configuration_and_index_sha256"]
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    inputs = case_tokens(tokenizer, {"new_test": chosen}, 512)
    log(phase="setup", examples=len(chosen), longest_input=max(len(row["tokens"]) for row in inputs),
        memory=guard.check("transfer_setup", health=True))
    states = stream_prefix(checkpoint, inputs, 63, guard)
    items = list(zip(inputs, states, strict=True))
    norm, projection = checkpoint.norm_and_head()
    block = checkpoint.block(63)
    before = evaluate(block, projection, norm, items, guard, "transfer_base")
    attach(block, settings["lora"])
    prefix = "language_model.model.layers.63."
    block.update(tree_unflatten([(key.removeprefix(prefix), value) for key, value in mx.load(str(adapter_file)).items()]))
    after = evaluate(block, projection, norm, items, guard, "transfer_after")
    evidence = LegalEvidenceHead(before[0]["feature"].size)
    untrained = evidence_statistics(evidence, before)
    evidence.load_weights(str(evidence_file))
    trained = evidence_statistics(evidence, before)
    result = {
        "method": "held-out likelihood of complete answers and binary evidence on frozen original hidden states",
        "seed": 331408, "adapter_sha256": result["checkpoint_sha256"],
        "base": statistics(before), "candidate": statistics(after),
        "base_by_category": by_category(before), "candidate_by_category": by_category(after),
        "evidence_untrained": untrained, "evidence_trained": trained,
        "example_ids": [row["id"] for row in chosen],
        "case_sha256": sha256(json.dumps(chosen, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "seconds": round(monotonic() - started, 2), "memory": guard.check("transfer_done", health=True),
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    log(phase="complete", **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "adapter", "test", "expanded", "config", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
