"""Expand D1 with qualified archival acts while protecting the frozen evaluation families."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path
import sqlite3
import zlib

from benchmarks.v5_data_engine import (SILVER_WEIGHTS, candidates, make_example, provenance, simple,
                                       validate_record, write_jsonl)
from benchmarks.v5_qualify import SELECT, conservative_scope, lineage_links, linked_roots, protected_families


def load_d1(root, manifest):
    splits = {}
    for name in ("train", "dev", "test"):
        path = root/f"{name}.jsonl"
        data = path.read_bytes()
        if sha256(data).hexdigest() != manifest["partitions"][name]["sha256"]:
            raise ValueError(f"D1 {name} has changed")
        splits[name] = [json.loads(line) for line in data.splitlines()]
    return splits


def rank(value):
    return int(sha256(value.encode()).hexdigest(),16)


def unique_key(row):
    return tuple(simple(row[key]) for key in ("question","document","answer"))


def shortlist(index_path, protected_ids):
    pools = defaultdict(list)
    with gzip.open(index_path,"rt",encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["id"] in protected_ids:
                continue
            for rule in row["r"]:
                limit = 2600 if rule == "numeric_threshold" else 1600
                pool = pools[rule]
                sample = (-rank(f"v6-d2:{rule}:{row['id']}"),row["id"])
                if len(pool) < limit:
                    heapq.heappush(pool,sample)
                elif sample > pool[0]:
                    heapq.heapreplace(pool,sample)
    selection = defaultdict(set)
    for rule, pool in pools.items():
        for _, uid in pool:
            selection[uid].add(rule)
    return selection


def collect(db, selected, stats):
    mapped, candidates_by_rule = defaultdict(set), defaultdict(list)
    for uid, expected in selected.items():
        record = db.execute(SELECT,(uid,)).fetchone()
        text = zlib.decompress(record[-1]).decode("utf-8")
        meta = provenance(record)
        mapped[meta["family"]].update(lineage_links(text))
        for rule, span, params in candidates(text,meta):
            if rule not in expected:
                continue
            row = make_example(text,meta,rule,span,params)
            if rejection := conservative_scope(text,row):
                stats[rejection] += 1
                continue
            candidates_by_rule[rule].append(row)
    return mapped, candidates_by_rule


def run(args):
    old = load_d1(args.d1,json.loads(args.d1_manifest.read_text()))
    held = old["dev"] + old["test"]
    seen_ids = {row["id"] for rows in old.values() for row in rows}
    stats = Counter()
    with sqlite3.connect(args.database.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        urls, reserved, protected_texts, prior_ids = protected_families(db,args.protect)
        selected = shortlist(args.index,seen_ids | prior_ids)
        mapped, qualified = collect(db,selected,stats)
        for row in [*old["train"], *held]:
            root = row.get("archive_family",row["family"])
            mapped[root].add(row["family"])
        canonical = linked_roots(mapped)
        families = {canonical(key) for key in reserved}
        families.update(canonical(row["family"]) for row in held)
        triples = {unique_key(row) for row in held}
        texts = protected_texts | {row["text_sha256"] for row in held}
        choices = []

        def append(row):
            key = canonical(row["family"])
            triple = unique_key(row)
            if key in families or row["url"] in urls or row["text_sha256"] in texts or triple in triples:
                stats["overlapping_source_or_example"] += 1
                return False
            validate_record(db,row)
            choices.append(row | {"archive_family":row.get("archive_family",row["family"]),"family":key})
            families.add(key)
            triples.add(triple)
            texts.add(row["text_sha256"])
            return True

        for row in old["train"]:
            append(row)
        inherited = len(choices)
        counts = Counter(row["rule"] for row in choices)
        ranked = {rule:iter(sorted(qualified[rule],key=lambda row:rank("d2:"+row["record_id"]))) for rule in SILVER_WEIGHTS}
        available = set(ranked)
        while len(choices) < args.size and available:
            rule = min(available,key=lambda key:(counts[key]/SILVER_WEIGHTS[key],key))
            for row in ranked[rule]:
                if append(row):
                    counts[rule] += 1
                    break
            else:
                available.remove(rule)
    args.output.mkdir(parents=True,exist_ok=False)
    dataset = args.output/"train.jsonl"
    write_jsonl(dataset,choices)
    report = {"target":args.size,"count":len(choices),"completely_filled":len(choices)==args.size,
              "inherited_d1_train":inherited,"new_silver":len(choices)-inherited,"gold":0,
              "rules":counts,"screen_rejections":stats,"held_d1_families":len(held),
              "scanned_archive_candidates":len(selected),"known_lineage_edges":sum(len(v) for v in mapped.values()),
              "sha256":sha256(dataset.read_bytes()).hexdigest(),
              "scope":"source-scoped archived skills; independent expert labels and open advice are separate"}
    args.report.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("database","index","d1","d1_manifest","output","report"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--protect",nargs="*",type=Path,default=[])
    cli.add_argument("--size",type=int,default=2000)
    run(cli.parse_args())
