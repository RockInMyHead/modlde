"""Freeze a first SILVER D3 partition from the reviewed D2 source contrasts."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from benchmarks.v5_data_engine import simple, write_jsonl


def main():
    source = Path("data-v6/d2-evidence-source-pairs/train.jsonl")
    manifest = json.loads(Path("reports/v6-d2-evidence-source-pairs.json").read_text())
    payload = source.read_bytes()
    if sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError("D2 inputs differ from their receipt")
    groups = defaultdict(list)
    for line in payload.splitlines():
        row = json.loads(line)
        if row["quote"] not in row["document"]:
            raise ValueError("A source quotation has changed")
        groups[row["comparison_group"]].append(row)
    for rows in groups.values():
        if len(rows) != 4 or len({r["label"] for r in rows}) != 4 or len({(r["question"], r["claim"]) for r in rows}) != 1:
            raise ValueError("Invalid source-only contrast")
    families = [row["family"] for rows in groups.values() for row in rows]
    if len(set(families)) != len(families):
        raise ValueError("An archive family would cross the partition")
    order = sorted(groups)
    random.Random(7).shuffle(order)
    training_text = {simple(row[field]) for key in order[7:] for row in groups[key]
                     for field in ("document", "quote")}
    quarantine = {key for key in order[:7] if any(simple(row[field]) in training_text
                  for row in groups[key] for field in ("document", "quote"))}
    output = Path("data-v7/d3-numeric")
    output.mkdir(parents=True, exist_ok=True)
    split = {}
    for name, keys in (("train", order[7:]), ("dev", order[:7])):
        rows = [r for key in keys for r in groups[key]]
        random.Random(81).shuffle(rows)
        rows = [row for row in rows if row["comparison_group"] not in quarantine]
        path = output / f"{name}.jsonl"
        write_jsonl(path, rows)
        split[name] = {"groups": len({r["comparison_group"] for r in rows}), "rows": len(rows),
                       "labels": Counter(r["label"] for r in rows),
                       "sha256": sha256(path.read_bytes()).hexdigest()}
    report = {"scope": "SILVER numerical source contrasts, no open court training records",
              "source_sha256": manifest["sha256"], "splits": split, "quarantined_dev_groups": sorted(quarantine),
              "question_and_claim_only_accuracy_ceiling": .25}
    Path("reports/v7-d3-numeric.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
