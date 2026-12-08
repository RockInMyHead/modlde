import json
from pathlib import Path
import unittest

from model.citation_v9 import CitationStatus as Status, Source, Span, verify


class CitationTest(unittest.TestCase):
    def setUp(self):
        self.document = Source("act", "Суд отказал.\n\nЖалоба подана.")
        self.other = Source("other", "Суд удовлетворил.")
        self.sources = {"act": self.document, "other": self.other}

    def check(self, *spans):
        return verify(self.sources, "act", self.document.digest, spans)

    def test_exact_and_out_of_order(self):
        self.assertEqual(self.check(Span(0, 12, "Суд отказал.")).status, Status.EXACT)
        separated = self.check(Span(0, 12), Span(14, 28))
        self.assertEqual(separated.source_fragments, ("Суд отказал.", "Жалоба подана."))
        self.assertEqual(separated.status, Status.EXACT_SEGMENTS)
        self.assertEqual(self.check(Span(14, 28), Span(0, 12)).status, Status.CITATION_INVALID_OFFSETS)

    def test_formatting_does_not_change_source(self):
        match = self.check(Span(0, 28, "Суд отказал. Жалоба подана."))
        self.assertEqual(match.status, Status.FORMATTING_ONLY)
        self.assertEqual(match.source_fragments, (self.document.text,))

    def test_wrong_document_and_claim(self):
        self.assertEqual(self.check(Span(0, 12, "Суд удовлетворил.")).status, Status.CITATION_WRONG_DOCUMENT)
        self.assertEqual(verify(self.sources, "act", self.other.digest, [Span(0, 12)]).status,
                         Status.CITATION_WRONG_DOCUMENT)
        self.assertEqual(self.check(Span(0, 12, "Суд отказал")).status, Status.CITATION_PARTIAL_MATCH)
        self.assertEqual(self.check(Span(0, 12, "Суд не отказал.")).status, Status.CITATION_NOT_FOUND)

    def test_real_v8_citations_and_tampered_offsets(self):
        cases = Path("data-v8/court-pilot.json")
        if not cases.is_file():
            self.skipTest("Frozen local public source fixture unavailable")
        docs = {c["prefix"]: c for c in json.loads(cases.read_bytes())["cases"]}
        raw = Path("data-v8/active-http.json")
        if not raw.is_file():
            self.skipTest("Local public chat replay unavailable")
        checked = 0
        for row in json.loads(raw.read_bytes())["cases"]:
            if quote := row.get("result", {}).get("citation"):
                key = row["id"]
                source = Source(key, docs[key]["document"])
                result = verify({key: source}, key, source.digest,
                                [Span(quote["start"], quote["end"], quote["text"])])
                self.assertEqual(result.status, Status.EXACT)
                shifted = verify({key: source}, key, source.digest,
                                 [Span(quote["start"]-1, quote["end"]-1, quote["text"])])
                self.assertEqual(shifted.status, Status.CITATION_INVALID_OFFSETS)
                checked += 1
        self.assertGreaterEqual(checked, 2)
