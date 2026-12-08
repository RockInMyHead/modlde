"""Freeze an outcome-balanced V8 pilot before running any candidate model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def main(args):
    payload = args.qualified.read_bytes()
    source = json.loads(payload)
    selected = []
    strata = ("dismissed", "granted", "mixed_or_partial")
    for outcome in strata:
        group = sorted((c for c in source["cases"] if c.get("outcome_proposal") == outcome),
                       key=lambda c: (len(c["document"]), c["prefix"]))
        if len(group) < 4:
            raise ValueError(f"{outcome} has fewer than four qualified cases")
        indexes = [i * (len(group) - 1) // 3 for i in range(4)]
        selected.extend(group[i] for i in indexes)
    selected.sort(key=lambda c: sha256(("v8-benchmark:" + c["prefix"]).encode()).digest())
    if len({c["case_group"] for c in selected}) != 12:
        raise ValueError("A case family repeats")
    for row in selected:
        if row["quote"] not in row["document"]:
            raise ValueError(f"Quote is missing from {row['prefix']}")
    cases = {**source, "cases": selected}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n")
    receipt = {"source_sha256": sha256(payload).hexdigest(),
               "holdout_sha256": sha256(args.output.read_bytes()).hexdigest(),
               "cap_tokens": 512, "still_reserved": 88,
               "criteria": ["outcome", "rationale", "application", "party_attribution",
                            "coverage", "literal_quotes", "critical_errors", "completion"],
               "cases": [{k: row[k] for k in ("prefix", "docket", "outcome_proposal")} |
                         {"characters": len(row["document"])} for row in selected]}
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("qualified", "output", "receipt"):
        cli.add_argument(name, type=Path)
    main(cli.parse_args())
