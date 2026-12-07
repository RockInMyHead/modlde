"""Recheck the objective claims of the V2 archive and courtroom benchmark queues."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import zlib

from benchmarks.build_extra27 import temporal


def observe(path, database):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    checked = 0
    labels = Counter()
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for row in rows:
            packed, source = db.execute("select text_zlib,source from documents where id=?", (row["id"],)).fetchone()
            raw = zlib.decompress(packed)
            text = raw.decode()
            assert source == row["url"] and sha256(raw).hexdigest() == row["source_sha256"]
            assert text[row["quote_start"]:row["quote_end"]] == row["quote"]
            category = row["category"]
            if category == "original_commencement":
                quote, offset, effective = temporal(text)
                event = datetime.strptime(re.search(r"\d{2}\.\d{2}\.\d{4}", row["question"])[0], "%d.%m.%Y").date()
                assert quote == row["quote"] and offset == row["quote_start"]
                assert row["reference"]["effective_from"] == effective.isoformat()
                expected = row["reference"]["in_force_by_event_under_quoted_clause"]
                assert expected == (event >= effective)
                labels[str(expected)] += 1
            elif category == "contradiction":
                assert row["reference"]["unsupported_text"] not in row["context"]
                labels[row["reference"]["supported"]] += 1
            checked += 1
    unified = set()
    for row in rows:
        question = row["question"].split("Утверждение А.", 1)[0].strip()
        question = re.sub(r"«[^»]+»", "«SPAN»", question)
        unified.add(re.sub(r"\d{2}\.\d{2}\.\d{4}", "DATE", question))
    return {"count": len(rows), "exact_source_verified": checked, "question_templates": len(unified),
            "labels": dict(labels), "qualification": {
                "free_quote": "literal exact-match control",
                "original_commencement": "date comparison within the quoted original clause",
                "contradiction": "syntactic contrast only; legal semantics unreviewed",
                "insufficiency": "single repeated missing-date pattern",
                "analysis": "legal-effect gold needs independent semantic review",
            }[rows[0]["category"]]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("repo", "archive", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    root = args.repo
    sizes = {}
    for file in ("free_quote", "analysis_extension"):
        sizes[file] = observe(root / "data-open27" / f"{file}.jsonl", args.archive / "federal_laws.sqlite")
    for file in ("contradiction", "insufficiency", "original_commencement"):
        sizes[file] = observe(root / "data-open27-expanded" / f"{file}.jsonl", args.archive / "all_acts.sqlite")
    queue = json.loads((root / "reports" / "v2-external-benchmarks.json").read_text())
    reviewed = json.loads((root / "reports" / "v2-reviewed-court-manifest.json").read_text())
    report = {"archival": sizes, "count_rechecked": sum(value["count"] for value in sizes.values()),
              "court": {"open_candidates": queue["court"]["open_review_candidates"],
                        "multi_step_candidates": queue["court"]["multi_step_review_candidates"],
                        "independently_reworked_against_full_act": reviewed["count"]}}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
