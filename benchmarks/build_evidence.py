"""Build grouped evidence pairs from public, archived federal laws."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import zlib

RULES = {
    "modality": (("вправе", "обязан"), ("допускается", "запрещается")),
    "time_unit": (("рабочих", "календарных"), ("месяцев", "лет")),
    "condition": (("при наличии", "при отсутствии"), ("до вступления", "после вступления")),
    "scope": (("распространяется", "не распространяется"), ("подлежит", "не подлежит")),
}
SIZE = {"test": 150, "validation": 60, "train": 250}
SEED = 71438
WORD = re.compile(r"[а-яё]+", re.I)
PRIVATE = re.compile(r"паспорт серия|(?:снилс|инн)\s*[:№]?\s*\d|[а-я0-9._%+-]+@[а-я0-9.-]+\.[а-я]{2,}|\+7[\s(\d)-]{10,}", re.I)
AMENDMENT = re.compile(r"^(?:о внесении|о признании утративш|о ратификации)", re.I)


def fold(text):
    return " ".join(WORD.findall(text.casefold().replace("ё", "е")))


def shingles(text):
    words = fold(text).split()
    return frozenset(zip(words, words[1:], words[2:]))


def mutation(quote):
    for category, pairs in RULES.items():
        for left, right in pairs:
            expression = re.compile(r"(?<!\w)(?:" + re.escape(right) + "|" + re.escape(left) + r")(?!\w)", re.I)
            matches = list(expression.finditer(quote))
            if len(matches) != 1:
                continue
            match = matches[0]
            replacement = right if match[0].casefold() == left else left
            if match[0][0].isupper():
                replacement = replacement.capitalize()
            return category, quote[:match.start()] + replacement + quote[match.end():]
    return None


def source_example(text, rng):
    paragraphs = list(re.finditer(r"[^\n]+", text))
    rng.shuffle(paragraphs)
    for paragraph in paragraphs:
        opening = paragraph[0]
        if not 75 <= len(opening.strip()) <= 280 or PRIVATE.search(opening):
            continue
        if not opening.rstrip().endswith((".", ";")) or "[В выдержке" in opening:
            continue
        lead = len(opening) - len(opening.lstrip())
        quote = opening.strip()
        change = mutation(quote)
        if not change:
            continue
        category, alternate = change
        if alternate.casefold() in text.casefold():
            continue
        left = text.rfind("\n", max(0, paragraph.start() - 230), paragraph.start() - 1)
        right = text.find("\n", paragraph.end() + 1, paragraph.end() + 240)
        start = paragraph.start() if left < 0 else left + 1
        end = paragraph.end() if right < 0 else right
        context = text[start:end]
        if len(context) > 550 or PRIVATE.search(context):
            continue
        return dict(context=context, quote=quote, altered=alternate, category=category,
                    quote_start=paragraph.start()+lead, quote_end=paragraph.start()+lead+len(quote))


def build(database, target, exclude_provenance=()):
    rng = random.Random(SEED)
    by_category = {key: [] for key in RULES}
    families = set()
    excluded_ids,excluded_families,excluded_urls=set(),set(),set()
    for path in exclude_provenance:
        for line in path.read_text().splitlines():
            row=json.loads(line)
            excluded_ids.add(row.get("document_id"))
            excluded_families.add(fold(row.get("document_family") or ""))
            excluded_urls.add(row.get("source"))
    seen = {key: [] for key in RULES}
    target.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ids = [row[0] for row in db.execute(
            "SELECT id FROM documents WHERE status='original_only' AND length(text_zlib) BETWEEN 600 AND 44000 ORDER BY id"
        )]
        rng.shuffle(ids)
        for identity in ids:
            if identity in excluded_ids:
                continue
            row = db.execute("SELECT title,date,source,text_zlib FROM documents WHERE id=?", (identity,)).fetchone()
            title, date, url, packed = row
            family = fold(title)
            if not title or not date or family in families or family in excluded_families or AMENDMENT.search(title):
                continue
            if url in excluded_urls or not url.startswith("https://pravo.gov.ru/"):
                continue
            text = zlib.decompress(packed).decode()
            example = source_example(text, rng)
            if not example:
                continue
            category = example["category"]
            if len(by_category[category]) >= 130:
                continue
            grams = shingles(example["quote"])
            if any(len(grams & other) / len(grams | other) >= .65 for other in seen[category]):
                continue
            seen[category].append(grams)
            families.add(family)
            by_category[category].append(dict(document_id=identity, family=family, title=title, date=date, url=url,
                                             source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                             verification_status="automatic_verbatim", **example))
            if all(len(group) >= 130 for group in by_category.values()):
                break
    groups = []
    for rows in by_category.values():
        rng.shuffle(rows)
        groups.extend(rows)
    assert len(groups) >= sum(SIZE.values()), {k: len(v) for k, v in by_category.items()}
    manifest = {"seed": SEED, "database": database.name, "split_rule": "one law family per pair",
                "excluded_prior_document_ids":len(excluded_ids-{None}),
                "excluded_provenance_sha256":[hashlib.sha256(path.read_bytes()).hexdigest() for path in exclude_provenance]}
    used = Counter()
    for split, amount in SIZE.items():
        rows = []
        turn = 0
        while len(rows) < amount:
            category = list(by_category)[turn % len(by_category)]
            turn += 1
            if by_category[category]:
                rows.append(by_category[category].pop())
        rng.shuffle(rows)
        used.update(row["category"] for row in rows)
        path = target / (split + ".jsonl")
        with path.open("w") as out:
            for row in rows:
                assert row["quote"] in row["context"] and row["altered"] not in row["context"]
                for correct_index in (0, 1):
                    options = [row["altered"], row["altered"]]
                    options[correct_index] = row["quote"]
                    out.write(json.dumps({**row, "options": options, "label": correct_index},
                                         ensure_ascii=False) + "\n")
        manifest[split] = {"law_families": len(rows), "paired_tasks": 2*len(rows),
                           "categories": dict(Counter(row["category"] for row in rows)),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (target/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("database", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--exclude-provenance", action="append", type=Path, default=[])
    args = cli.parse_args()
    build(args.database,args.output,args.exclude_provenance)
