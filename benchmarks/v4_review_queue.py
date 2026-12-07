"""Stratify candidate laws for independent expert review without generating labels."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import zlib


TYPES = {"Федеральный закон", "Федеральный конституционный закон", "Постановление", "Приказ", "Указ"}
BANDS = ((1960, 1994), (1995, 2009), (2010, 2019), (2020, 2026))
SECTION = re.compile(r"(?m)^(?:Статья\s+\d+|Раздел\s+[IVX]+|[1-9]\d?\.\s+)")


def candidate(db, row):
    ranking, source_id, url, title, raw_date, status, kind, xml_sha, family = row
    raw, = db.execute("SELECT text_zlib FROM documents WHERE id=?", (source_id,)).fetchone()
    text = zlib.decompress(raw).decode() if raw else ""
    if len(text) < 400:
        return None
    match = SECTION.search(text)
    start = match.start() if match else 0
    stop = min(start + 1800, len(text))
    return {"id": source_id, "archive_rank": ranking, "family": family, "source": url, "title": title,
            "date": raw_date, "edition_status": status, "act_type": kind, "xml_sha256": xml_sha,
            "archive_text_sha256": sha256(text.encode()).hexdigest(), "excerpt": text[start:stop],
            "excerpt_offsets": [start, stop], "state": "requires_independent_review"}


def make(args):
    exclusions = set()
    for part in ("train", "dev"):
        for line in (args.data / f"{part}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["source"]:
                exclusions.add(row["source"])
    for line in (args.prior_test / "test.jsonl").read_text().splitlines():
        exclusions.add(json.loads(line)["url"])
    groups = defaultdict(list)
    excluded, scanned = 0, 0
    seen_xml, seen_families = set(), set()
    sql = """SELECT id,source,title,date,status,json_extract(metadata_json,'$.doc_typeIPS'),
                    xml_sha256,json_extract(metadata_json,'$.pravogovruNd')
             FROM documents ORDER BY id"""
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        for source_id, url, title, raw_date, status, kind, xml_sha, nd in db.execute(sql):
            scanned += 1
            family = nd or url
            if url in exclusions:
                excluded += 1
                continue
            if kind not in TYPES or not all((title, url, xml_sha, family, raw_date)):
                continue
            try:
                year = datetime.strptime(raw_date, "%d.%m.%Y").year
            except ValueError:
                continue
            band = next((lo for lo, hi in BANDS if lo <= year <= hi), None)
            if band is None or status != "original_only" or family in seen_families or xml_sha in seen_xml:
                continue
            seen_families.add(family)
            seen_xml.add(xml_sha)
            ranking = sha256(f"v4-candidate:{source_id}".encode()).hexdigest()
            groups[kind, band].append((ranking, source_id, url, title, raw_date, status, kind, xml_sha, family))
        strata = [iter(sorted(rows)) for _, rows in sorted(groups.items())]
        selected, hashes = [], set()
        while strata and len(selected) < args.count:
            active = []
            for group in strata:
                item = next(group, None)
                if item is None:
                    continue
                active.append(group)
                row = candidate(db, item)
                if row and row["archive_text_sha256"] not in hashes:
                    hashes.add(row["archive_text_sha256"])
                    selected.append(row)
                    if len(selected) == args.count:
                        break
            strata = active
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
    summary = {"archive_rows_scanned": scanned, "preceding_splits_excluded_by_url": excluded,
               "pending_independent_review": len(selected), "new_qualified_examples": 0,
               "by_act_type": dict(Counter(row["act_type"] for row in selected)),
               "sha256": sha256(args.output.read_bytes()).hexdigest()}
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for field in ("database", "data", "prior_test", "output", "report"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--count", type=int, default=500)
    make(cli.parse_args())
