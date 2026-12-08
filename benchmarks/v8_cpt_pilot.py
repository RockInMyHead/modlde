"""Prepare and count a source-pinned continued-pretraining corpus pilot."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import unicodedata
import zlib

from tokenizers import Tokenizer


KINDS = {"Постановление", "Приказ", "Закон", "Решение", "Письмо", "Договор"}
PER_KIND = 8


def load_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "engine", "tokenizer", "corpus", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    protected = {row["family"] for split in ("test", "dev")
                 for row in load_rows(args.engine / f"{split}.jsonl")}
    labels = load_rows(args.engine / "train.jsonl")
    labels.sort(key=lambda row: sha256(("v8-cpt:" + row["id"]).encode()).digest())
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    seen_text = set()
    counts = Counter()
    sources = []
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db, args.corpus.open("w") as out:
        for label in labels:
            kind, family = label["kind"], label["family"]
            if kind not in KINDS or counts[kind] >= PER_KIND or family in protected:
                continue
            row = db.execute("SELECT text_zlib, xml_sha256 FROM documents WHERE id=?", (label["id"],)).fetchone()
            if row is None or row[1] != label["xml_sha256"]:
                raise ValueError(f"Archive provenance mismatch for {label['id']}")
            text = zlib.decompress(row[0]).decode()
            cleaned = unicodedata.normalize("NFC", text.replace("\r\n", "\n")).strip()
            fingerprint = sha256(" ".join(cleaned.split()).encode()).hexdigest()
            if not cleaned or fingerprint in seen_text:
                continue
            seen_text.add(fingerprint)
            protected.add(family)
            counts[kind] += 1
            metadata = {k: label[k] for k in ("id", "url", "kind", "date", "family", "revision_scope", "xml_sha256")}
            metadata.update(text_sha256=sha256(cleaned.encode()).hexdigest(),
                            tokens=len(tokenizer.encode(cleaned, add_special_tokens=False).ids))
            sources.append(metadata)
            out.write(json.dumps({**metadata, "text": cleaned}, ensure_ascii=False) + "\n")

    report = {"state": "archive_corpus_pilot_requires_rights_and_quality_review",
              "documents": len(sources), "kinds": dict(counts), "tokens": sum(item["tokens"] for item in sources),
              "tokenizer_sha256": sha256(args.tokenizer.read_bytes()).hexdigest(),
              "corpus_sha256": sha256(args.corpus.read_bytes()).hexdigest(), "sources": sources}
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
