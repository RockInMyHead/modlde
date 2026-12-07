"""Verify corpus provenance and balance across both sides of evidence examples."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from benchmarks.v5_data_engine import simple, validate_record
from benchmarks.v5_strategy_inputs import CLASSES, EVIDENCE_GROUPS


def rows(path, digest):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"Input differs from its manifest: {path}")
    return [json.loads(line) for line in payload.splitlines()]


def balanced(entries, group):
    labels = defaultdict(Counter)
    for row in entries:
        labels[row["family"], row[group]][row["label"]] += 1
    if not labels or any(set(counts) != set(CLASSES) or set(counts.values()) != {1} for counts in labels.values()):
        raise ValueError(f"A single {group} identifies an evidence class within its family")
    return len(labels)


def relative_group_position(row):
    target = row["claim"].removeprefix("Группа ").split(".",1)[0]
    unknown, = re.findall(r"Группа ([АБВГ]), вариант А — не указано, вариант Б — не указано\.", row["question"])
    return (EVIDENCE_GROUPS.index(target)-EVIDENCE_GROUPS.index(unknown)) % len(EVIDENCE_GROUPS)


def position_probe(entries):
    by_position = defaultdict(Counter)
    for row in entries:
        by_position[relative_group_position(row)][row["label"]] += 1
    correct = sum(counts.most_common(1)[0][1] for counts in by_position.values())
    return correct / len(entries)


def strategy_audit(entries, source):
    if {r["family"] for r in entries["s2"]} != set(source):
        raise ValueError("An S2 answer is missing or added")
    for group, records in entries.items():
        for row in records:
            original = source[row["family"]]
            if row["record_id"] != original["record_id"] or row["text_sha256"] != original["text_sha256"]:
                raise ValueError("A strategy row belongs to another source")
            if group == "s1":
                if row["text"] != original["quote"]:
                    raise ValueError("A continued-pretraining fragment differs from the quote")
            elif row["document"] != original["document"] or row["quote"] != original["quote"]:
                raise ValueError("A supervised source differs from the qualified corpus")
    s3 = defaultdict(list)
    for row in entries["s3"]:
        s3[row["family"]].append(row)
    for pair in s3.values():
        first, second = pair
        if (first["chosen"], first["rejected"]) != (second["rejected"], second["chosen"]):
            raise ValueError("S3 preference must reverse with the facts")
        if first["question"] == second["question"] or "answer" in first or "answer" in second:
            raise ValueError("S3 facts did not change or the input includes the target answer")
        if any(not row[key].endswith(row["quote"]) for row in pair for key in ("chosen", "rejected")):
            raise ValueError("S3 must hold the quote fixed")
    s5 = entries["s5"]
    if any("answer" in row for row in s5):
        raise ValueError("The evidence input includes the target legal answer")
    position_accuracy = position_probe(s5)
    if position_accuracy == 1:
        raise ValueError("A relative group position fully reveals the evidence labels")
    return {"s1_distinct_fragments":len(entries["s1"]), "s2_families":len(source), "mirrored_s3_families":len(s3),
            "s5_families":len({row["family"] for row in s5}), "s5_label_counts":Counter(row["label"] for row in s5),
            "s5_balanced_claims":balanced(s5,"claim"), "s5_balanced_fact_sets":balanced(s5,"question"),
            "max_s5_label_by_relative_group_position":position_accuracy,
            "max_s3_preference_by_text_only":.5, "max_s5_label_by_claim_or_question_only":.25}


def run(args):
    corpus = json.loads(args.qualification.read_text())["partitions"]
    strategies = json.loads(args.manifest.read_text())
    families, triples, s1_text = set(), set(), set()
    result = {}
    with sqlite3.connect(args.database.resolve().as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        for split, expected in (("train",500),("dev",64),("test",64)):
            records = rows(args.dataset/f"{split}.jsonl", corpus[split]["sha256"])
            if len(records) != expected:
                raise ValueError(f"{split} has {len(records)} examples, expected {expected}")
            for record in records:
                validate_record(db, record)
                xml, url = db.execute("SELECT xml_sha256, source FROM documents WHERE id=?",(record["id"],)).fetchone()
                if not xml or xml != record["xml_sha256"] or url != record["url"]:
                    raise ValueError("The immutable archive identity does not match the record")
                triple = tuple(simple(record[key]) for key in ("question", "document", "answer"))
                family = record["family"]
                if family in families or triple in triples:
                    raise ValueError("Repeated family or presented example")
                families.add(family)
                triples.add(triple)
            entries = {name: rows(args.strategies/f"{split}-{name}.jsonl", strategies[split][name]["sha256"])
                       for name in ("s1", "s2", "s3", "s5")}
            for item in entries["s1"]:
                normalized = " ".join(item["text"].split()).casefold()
                if normalized in s1_text:
                    raise ValueError("A continued-pretraining fragment appears twice")
                s1_text.add(normalized)
            result[split] = strategy_audit(entries, {row["family"]:row for row in records}) | {
                "provenance_and_literal_span_verified":len(records),
                "distinct_literal_quotes":len({r["quote"] for r in records}),
            }
    result["total_unique_families"] = len(families)
    args.report.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("database", "dataset", "qualification", "strategies", "manifest", "report"):
        cli.add_argument(key, type=Path)
    run(cli.parse_args())
