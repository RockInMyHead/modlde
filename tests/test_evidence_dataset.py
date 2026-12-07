"""Regression checks for the legal-evidence benchmark and split manifest."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
ARCHIVE = ROOT.parent/"legal-local-pilot"/"recovery"/"data"/"federal_laws.sqlite"
PRIOR = ROOT.parent.parent/"outputs"/"vindex-law-sft"/"data"/"provenance.jsonl"


class EvidenceDatasetTests(unittest.TestCase):
    def test_splits_are_disjoint_and_pairs_have_same_evidence(self):
        manifest=json.loads((DATA/"manifest.json").read_text())
        prior=[json.loads(line) for line in PRIOR.read_text().splitlines()]
        used_ids={row.get("document_id") for row in prior}
        used_urls={row.get("source") for row in prior}
        previous_families=set()
        previous_documents=set()
        for split in ("train", "validation", "test"):
            path=DATA/(split+".jsonl")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),manifest[split]["sha256"])
            pairs=defaultdict(list)
            for line in path.read_text().splitlines():
                row=json.loads(line)
                self.assertNotIn(row["document_id"],used_ids)
                self.assertNotIn(row["url"],used_urls)
                pairs[row["document_id"]].append(row)
                self.assertEqual(row["options"][row["label"]],row["quote"])
                self.assertIn(row["quote"],row["context"])
                self.assertNotIn(row["altered"],row["context"])
                self.assertEqual(row["verification_status"],"automatic_verbatim")
            families={pair[0]["family"] for pair in pairs.values()}
            self.assertEqual(len(families),manifest[split]["law_families"])
            self.assertFalse(families & previous_families)
            self.assertFalse(pairs.keys() & previous_documents)
            previous_families.update(families)
            previous_documents.update(pairs)
            for pair in pairs.values():
                self.assertEqual(len(pair),2)
                self.assertEqual(pair[0]["context"],pair[1]["context"])
                self.assertEqual(pair[0]["options"],list(reversed(pair[1]["options"])))
                self.assertNotEqual(pair[0]["label"],pair[1]["label"])

    def test_every_label_points_to_immutable_source_offsets(self):
        with sqlite3.connect(ARCHIVE.as_uri()+"?mode=ro",uri=True) as db:
            for path in DATA.glob("*.jsonl"):
                for line in path.read_text().splitlines():
                    row=json.loads(line)
                    if row["label"]!=0:
                        continue
                    packed,url=db.execute("select text_zlib,source from documents where id=?",(row["document_id"],)).fetchone()
                    raw=zlib.decompress(packed)
                    text=raw.decode()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(),row["source_sha256"])
                    self.assertEqual(url,row["url"])
                    self.assertEqual(text[row["quote_start"]:row["quote_end"]],row["quote"])
                    self.assertIn(row["context"],text)


if __name__=="__main__":
    unittest.main()
