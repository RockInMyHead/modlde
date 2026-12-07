"""Verify law sources and test that calendar-day metadata predicts no labels."""
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import unittest
import zlib

from benchmarks.build_evidence import fold
from benchmarks.temporal_v3 import dated, source_clause


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "legal-local-pilot" / "recovery" / "data" / "all_acts.sqlite"


class TemporalV3Tests(unittest.TestCase):
    def test_pinned_splits_have_distinct_acts_and_anchors(self):
        manifest = json.loads((ROOT / "data-v3" / "manifest.json").read_text())
        seen = {"id": set(), "family": set(), "url": set(), "quote": set()}
        with sqlite3.connect(ARCHIVE.as_uri() + "?mode=ro", uri=True) as db:
            for split in ("train", "dev", "test"):
                payload = (ROOT / "data-v3" / f"{split}.jsonl").read_bytes()
                self.assertEqual(sha256(payload).hexdigest(), manifest[split]["sha256"])
                rows = [json.loads(line) for line in payload.splitlines()]
                self.assertEqual(len(rows), manifest[split]["count"])
                occupancy = Counter()
                for row in rows:
                    for field, pool in seen.items():
                        key = fold(row[field]) if field == "quote" else row[field]
                        self.assertNotIn(key, pool)
                        pool.add(key)
                    packed, url = db.execute(
                        "select text_zlib,source from documents where id=?", (row["id"],)
                    ).fetchone()
                    raw = zlib.decompress(packed)
                    text = raw.decode()
                    self.assertEqual(sha256(raw).hexdigest(), row["source_sha256"])
                    self.assertEqual(url, row["url"])
                    self.assertEqual(text[row["quote_start"]:row["quote_end"]], row["quote"])
                    self.assertIn(row["quote"], row["target"])
                    self.assertIn(row["quote"], row["foil"])
                    category = row["category"]
                    reference = row["reference"]
                    if category == "publication_unknown":
                        occupancy[(category, 0, reference["publication_date_present"])] += 1
                    else:
                        _, _, match = source_clause(text, category)
                        boundary = dated(match)
                        self.assertEqual(boundary.isoformat(), reference["boundary"])
                        event = date.fromisoformat(reference["event"])
                        self.assertEqual(event >= boundary, reference["qualifies"])
                        occupancy[(category, event.day, event >= boundary)] += 1
                for category, day, value in occupancy:
                    self.assertEqual(occupancy[category, day, value], occupancy[category, day, not value])

    def test_reworked_judicial_tasks_point_to_full_source(self):
        manifest = json.loads((ROOT / "reports" / "v3-court-fixes.json").read_text())
        payload = (ROOT / "external-eval" / "court-reviewed-v3.jsonl").read_bytes()
        self.assertEqual(sha256(payload).hexdigest(), manifest["sha256"])
        cases = [json.loads(line) for line in payload.splitlines()]
        self.assertEqual(len(cases), manifest["count"])
        self.assertEqual(len({case["source_sha256"] for case in cases}), len(cases))
        for case in cases:
            self.assertEqual(sha256(case["context"].encode()).hexdigest(), case["source_sha256"])
            for span in case["evidence_spans"]:
                self.assertEqual(case["context"][span["start"]:span["end"]], span["text"])
