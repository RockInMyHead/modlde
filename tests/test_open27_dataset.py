"""Verify split isolation and literal source spans for the 27B evaluation."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import unittest
import zlib

from benchmarks.build_open27 import excluded


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "legal-local-pilot" / "recovery" / "data"
PRIOR = ROOT.parent.parent / "outputs" / "vindex-law-sft" / "data" / "provenance.jsonl"


class Open27Tests(unittest.TestCase):
    def test_disjoint_source_families_and_literal_spans(self):
        used = excluded([PRIOR, *(ROOT / "data" / f"{name}.jsonl" for name in ("train", "validation", "test"))])
        sets = (
            ("data-open27", "federal_laws.sqlite", "manifest.json",
             {"train": 32, "dev": 12, "test": 24, "free_quote": 300, "analysis_extension": 80}),
            ("data-open27-expanded", "all_acts.sqlite", "extra-manifest.json",
             {"contradiction": 200, "insufficiency": 200, "original_commencement": 100}),
        )
        for folder, database, manifest_name, splits in sets:
            data = ROOT / folder
            manifest = json.loads((data / manifest_name).read_text())
            with sqlite3.connect((ARCHIVE / database).as_uri() + "?mode=ro", uri=True) as db:
                for split, expected in splits.items():
                    payload = (data / f"{split}.jsonl").read_bytes()
                    self.assertEqual(sha256(payload).hexdigest(), manifest[split]["sha256"])
                    rows = [json.loads(line) for line in payload.splitlines()]
                    self.assertEqual(len(rows), expected)
                    for row in rows:
                        with self.subTest(split=split, doc=row["document_id"]):
                            for kind, field in (("ids", "document_id"), ("urls", "url"), ("families", "family")):
                                self.assertNotIn(row[field], used[kind])
                                used[kind].add(row[field])
                            packed, source = db.execute(
                                "select text_zlib,source from documents where id=?", (row["document_id"],)
                            ).fetchone()
                            raw = zlib.decompress(packed)
                            literal = raw.decode()[row["quote_start"]:row["quote_end"]]
                            self.assertEqual(sha256(raw).hexdigest(), row["source_sha256"])
                            self.assertEqual(source, row["url"])
                            self.assertEqual(literal, row["quote"])
                            self.assertIn(literal, row["context"])

    def test_external_queue_has_disjoint_case_groups(self):
        source = ROOT / "external-eval"
        report = json.loads((ROOT / "reports" / "v2-external-benchmarks.json").read_text())
        used = set()
        for split in ("court-open-review.jsonl", "court-multistep-review.jsonl"):
            payload = (source / split).read_bytes()
            self.assertEqual(sha256(payload).hexdigest(), report["outputs"][split]["sha256"])
            rows = [json.loads(line) for line in payload.splitlines()]
            self.assertEqual(len(rows), report["outputs"][split]["rows"])
            for row in rows:
                self.assertNotIn(row["case_group"], used)
                used.add(row["case_group"])
                self.assertEqual(row["review_state"], "requires_independent_review")
                if "steps" in row:
                    self.assertEqual(len({step["question"] for step in row["steps"]}), 2)

    def test_reviewed_court_references_match_full_acts(self):
        manifest = json.loads((ROOT / "reports" / "v2-reviewed-court-manifest.json").read_text())
        payload = (ROOT / "external-eval" / "court-reviewed.jsonl").read_bytes()
        self.assertEqual(sha256(payload).hexdigest(), manifest["sha256"])
        cases = [json.loads(line) for line in payload.splitlines()]
        self.assertEqual(len(cases), manifest["count"])
        self.assertEqual(len({case["source_sha256"] for case in cases}), len(cases))
        for case in cases:
            self.assertEqual(sha256(case["context"].encode()).hexdigest(), case["source_sha256"])
            for span in case["verbatim_spans"]:
                self.assertEqual(case["context"][span["start"]:span["end"]], span["text"])
