"""Build a small, source-bounded temporal reasoning pilot from actual legal acts."""
import argparse
from datetime import date, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sqlite3
import zlib

from benchmarks.build_evidence import fold
from benchmarks.build_extra27 import MONTHS, SENSITIVE
from benchmarks.build_open27 import excluded


CALENDAR = r"(\d{1,2}) (" + "|".join(MONTHS) + r") (\d{4}) (?:года|г\.)"
ACT = r"настоящ(?:ий федеральный закон|ее постановление|ий указ|ий приказ)"
PATTERNS = {
    "deferred": re.compile(ACT + r" вступает в силу со дня (?:его )?официального опубликования, за исключением [^\n]{7,180}?вступа(?:ет|ют) в силу с " + CALENDAR, re.I),
    "retroactive": re.compile(ACT + r" распространяется на правоотношения, возникшие с " + CALENDAR, re.I),
    "commencement": re.compile(ACT + r" вступает в силу с " + CALENDAR, re.I),
    "publication_unknown": re.compile(ACT + r" вступает в силу со дня (?:его )?официального опубликования", re.I),
}
SPLITS = {"train": 4, "dev": 2, "test": 4}
PUBLICATION_SPLITS = SPLITS | {"test": 2}


def dated(match):
    day, month, year = match.groups()
    return date(int(year), MONTHS[month.lower()], int(day))


def source_clause(text, category):
    matches = list(PATTERNS[category].finditer(text))
    if len(matches) != 1:
        return None
    match, = matches
    left = text.rfind("\n", 0, match.start()) + 1
    right = text.find("\n", match.end())
    right = len(text) if right == -1 else right
    line = text[left:right].strip()
    if not line.endswith(".") or len(line) > 370:
        return None
    suffix = text[match.end():right].strip()
    if suffix not in ("", "."):
        return None
    line_start = left + len(text[left:right]) - len(text[left:right].lstrip())
    if category in ("deferred", "retroactive"):
        before = line[:match.start() - line_start].rstrip()
        if not re.fullmatch(r"(?:\d+\.)?", before):
            return None
    return line, line_start, match


def sample(category, clause, signing, index):
    quote, start, match = clause
    context = f"Дата акта в реквизитах: {signing:%d.%m.%Y}.\n{quote}"
    before = index % 2 == 0
    if category == "publication_unknown":
        question = "Назови точную дату начала действия либо обоснуй невозможность её определить, и дословно выпиши правило."
        publication = signing + timedelta(days=2 + index % 4)
        if before:
            correct = ("Точная дата неизвестна. Начало действия связано с официальным опубликованием, "
                       "дата которого не приведена.")
        else:
            question = (f"Для целей задачи считай установленной датой официального опубликования {publication:%d.%m.%Y}. "
                        + question)
            correct = (f"Дата начала действия — {publication:%d.%m.%Y}, поскольку в этот день, "
                       "по заданным обстоятельствам, акт официально опубликован.")
        wrong = f"Дата начала действия — {signing:%d.%m.%Y}, поскольку это дата в реквизитах акта."
        reference = {"signing": signing.isoformat(), "publication_date_present": not before,
                     "stipulated_publication_for_question": publication.isoformat() if not before else None}
    else:
        boundary = dated(match)
        if category == "retroactive" and boundary >= signing:
            return None
        if category != "retroactive" and boundary <= signing:
            return None
        # Both outcomes use the same event days within twelve-act cycles.
        event_day = (1, 15, 25)[(index // 2) % 3]
        month_offset = -1 if before else 1
        year, month = divmod(boundary.year * 12 + boundary.month - 1 + month_offset, 12)
        event = date(year, month + 1, event_day)
        reference = {"signing": signing.isoformat(), "boundary": boundary.isoformat(),
                     "event": event.isoformat(), "qualifies": not before}
        yes, no = "подпадает", "не подпадает"
        actual, inverted = (no, yes) if before else (yes, no)
        if category == "retroactive":
            question = (f"Правоотношение возникло {event:%d.%m.%Y}. Подпадает ли оно под оговорку о распространении? "
                        "Назови дату охвата, поясни, можно ли установить дату вступления акта в силу, и процитируй оговорку.")
            actual = f"Правоотношение {actual} под оговорку."
            inverted = f"Правоотношение {inverted} под оговорку."
            distinction = f"Охват начинается {boundary:%d.%m.%Y}. Дата вступления акта в силу из этой оговорки не следует."
        elif category == "deferred":
            question = (f"Событие по прямо перечисленным в исключении положениям произошло {event:%d.%m.%Y}. "
                        "Применимы ли эти положения к этому событию по указанным датам? "
                        "Назови дату исключения, объясни общее правило и процитируй предложение.")
            actual = f"Событие {actual} под действие указанных положений по дате."
            inverted = f"Событие {inverted} под действие указанных положений по дате."
            distinction = (f"Для исключения действует дата {boundary:%d.%m.%Y}. Для остальных положений указан день "
                           "официального опубликования, точная дата которого здесь отсутствует.")
        else:
            question = (f"Событие произошло {event:%d.%m.%Y}. По приведённой норме вступил ли акт в силу к этому дню? "
                        "Различи дату в реквизитах и дату вступления, затем процитируй правило.")
            statuses = {True: "К дате события акт ещё не вступил в силу.", False: "К дате события акт уже вступил в силу."}
            actual, inverted = statuses[before], statuses[not before]
            distinction = (f"Дата акта в реквизитах — {signing:%d.%m.%Y}. "
                           f"Дата вступления по выдержке — {boundary:%d.%m.%Y}.")
        correct, wrong = f"{actual} {distinction}", f"{inverted} {distinction}"
    return {
        "category": category, "context": context, "question": question, "quote": quote,
        "quote_start": start, "quote_end": start + len(quote), "target": correct + "\n" + quote,
        "foil": wrong + "\n" + quote, "reference": reference,
        "scope": "provided_historical_text_only",
    }


def build(archive, output, previous):
    used = excluded(previous)
    randomizer = random.Random(271263)
    selected = {key: [] for key in PATTERNS}
    seen_clauses = set()
    counts = {category: PUBLICATION_SPLITS if category == "publication_unknown" else SPLITS for category in selected}
    targets = {category: sum(splits.values()) for category, splits in counts.items()}
    with sqlite3.connect(archive.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ids = [row[0] for row in db.execute(
            "select id from documents where status='original_only' and length(text_zlib) between 420 and 60000 order by id"
        )]
        randomizer.shuffle(ids)
        for doc in ids:
            if doc in used["ids"]:
                continue
            title, url, date_text, packed = db.execute(
                "select title,source,date,text_zlib from documents where id=?", (doc,)
            ).fetchone()
            family = fold(title)
            if not (family and date_text and url.startswith("https://pravo.gov.ru/")):
                continue
            if family in used["families"] or url in used["urls"]:
                continue
            try:
                signing = datetime.strptime(date_text, "%d.%m.%Y").date()
            except ValueError:
                continue
            raw = zlib.decompress(packed)
            text = raw.decode()
            if SENSITIVE.search(text):
                continue
            for category in selected:
                if len(selected[category]) == targets[category]:
                    continue
                clause = source_clause(text, category)
                if not clause:
                    continue
                try:
                    result = sample(category, clause, signing, index=len(selected[category]))
                except ValueError:
                    continue
                if not result:
                    continue
                signature = fold(result["quote"])
                if signature in seen_clauses:
                    continue
                seen_clauses.add(signature)
                assert text[result["quote_start"]:result["quote_end"]] == result["quote"]
                result.update(id=doc, document_id=doc, title=title, family=family,
                              url=url, source_sha256=sha256(raw).hexdigest())
                selected[category].append(result)
                used["ids"].add(doc)
                used["families"].add(family)
                used["urls"].add(url)
                break
            if all(len(rows) == targets[category] for category, rows in selected.items()):
                break
    if any(len(rows) != targets[category] for category, rows in selected.items()):
        raise ValueError(f"Too few qualifying independent legal acts: {[(k, len(v)) for k, v in selected.items()]}")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"seed": 271263, "counts_per_category": counts, "method": "original clauses, date-order counterfactuals"}
    by_split = {split: [] for split in SPLITS}
    for category, cases in selected.items():
        begin = 0
        for split, count in counts[category].items():
            by_split[split].extend(cases[begin:begin + count])
            begin += count
    for split, rows in by_split.items():
        randomizer.shuffle(rows)
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        (output / f"{split}.jsonl").write_bytes(payload)
        manifest[split] = {"count": len(rows), "sha256": sha256(payload).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--exclude", type=Path, action="append", default=[])
    args = cli.parse_args()
    print(json.dumps(build(args.archive, args.output, args.exclude), ensure_ascii=False))
