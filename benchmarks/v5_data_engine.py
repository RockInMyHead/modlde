"""Index archived acts and build source-scoped SILVER benchmark records."""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from hashlib import sha256
import gzip
import heapq
import json
from pathlib import Path
import re
import sqlite3
import time
import zlib


MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
DATE = r"(?P<day>\d{1,2})\s+(?P<month>" + "|".join(MONTHS) + r")\s+(?P<year>\d{4})\s*г(?:ода|\.)?"
NUMBERS = r"\d+(?:\.\d+){0,4}"
SECTION = re.compile(r"(?m)^[ \t]*(?:(Статья|Часть|Глава|Раздел|Подраздел|Подпункт|Пункт)\s+("
                     + NUMBERS + r"|[IVXL]+)|(" + NUMBERS + r")[.)](?=\s))", re.I)
PARAGRAPH = re.compile(r"(?m)^\s*(?P<quote>[^\r\n\s][^\r\n]{16,700}?\.)\s*$")
MASKS = {
    "condition": re.compile(r"\b(?:при условии|в случае|при наличии|если)\b", re.I),
    "exception": re.compile(r"\b(?:за исключением|кроме случая|не распространяется|если иное)\b", re.I),
    "duty": re.compile(r"\b(?:обязан[аы]?|подлежит|необходимо)\b", re.I),
    "ban": re.compile(r"\b(?:запрещается|не допускается|не вправе)\b", re.I),
    "permission": re.compile(r"\b(?:допускается|вправе|разрешается)\b", re.I),
    "reference": re.compile(r"\b(?:в соответствии с|предусмотренн\w+ стать\w+|согласно пункту)\b", re.I),
    "transition": re.compile(r"\b(?:вступает в силу|переходные положения|до вступления|со дня официального опубликования)\b", re.I),
    "revision": re.compile(r"\b(?:внести изменения|изложить в следующей редакции|признать утративш)\w*", re.I),
}
PREFIX = rf"(?:{NUMBERS}[.)]\s+)?"
RULES = {
    "commencement_date": re.compile(PREFIX+r'(?:Настоящ[\w]+\s+(?:Федеральный закон|федеральный конституционный закон|закон|указ|приказ|постановление|распоряжение))\s+вступает в силу с\s+'+DATE+r'\.?\s*\.', re.I),
    "commencement_publication": re.compile(PREFIX+r"Настоящ\w+\s+(?:Федеральный закон|федеральный конституционный закон|закон|указ|приказ|постановление|распоряжение)\s+вступает в силу\s+(?:со дня|с даты)\s+(?:его )?официального опубликования\.", re.I),
    "approval": re.compile(PREFIX+r"Утвердить (?:прилагаем\w+|представленн\w+)\s+(?P<object>[^.;:\n]{12,210})\.", re.I),
    "repeal": re.compile(PREFIX+r"Признать утративш\w+ силу (?P<object>[^;:\n]{12,270})\.", re.I),
    "first_reading": re.compile(PREFIX+r"Принять в первом чтении (?P<object>проект федерального закона №\s*\d+(?:-\d+)?[^;:\n]{0,240})\.", re.I),
    "exclusive_condition": re.compile(PREFIX+r"(?P<action>[^;:.]{8,190}?)\s+допускается только (?:в случае|при условии|при наличии)\s+(?P<condition>[^;:.]{8,150})\.", re.I),
}
THRESHOLD = re.compile(r"\bне\s+(?P<op>более|менее)\s+(?P<number>[1-9]\d{0,3})\s+(?P<unit>календарных дней|рабочих дней|календарных суток|рабочих часов|процентов|лет|дней|месяцев|рублей|суток)\b", re.I)
AMENDMENT = re.compile(r"^(?:о внесении \w+|о признании \w+|об изменении|о приостановлении|о продлении)\s+", re.I)
BILL = re.compile(r"проект[аеуы]? федерального закона\s*№\s*(\d+-\d+)", re.I)
ACT_REF = re.compile(r"(?P<kind>федеральн\w+\s+(?:конституционн\w+\s+)?закон\w*|приказ\w*|постановлени\w*|указ\w*|распоряжени\w*)"
                     r"[^\n;«]{0,100}?\bот\s+(?P<date>\d\d\.\d\d\.\d{4})\s+(?:№|N)\s*(?P<number>\d+(?:-[А-ЯA-Z\d]+)?)", re.I)
SILVER_WEIGHTS = {"commencement_date": 80, "commencement_publication": 70, "numeric_threshold": 90,
                  "approval": 60, "repeal": 70, "first_reading": 80, "exclusive_condition": 50}


def simple(value):
    return " ".join((value or "").casefold().replace("ё", "е").split()).strip(' «»"')


def official_kind(value):
    words = simple(value)
    for stem, value in (("конституцион", "фкз"), ("федеральн", "фз"), ("приказ", "приказ"),
                        ("постановлен", "постановление"), ("указ", "указ"), ("распоряжен", "распоряжение")):
        if stem in words:
            return value
    return words


def provenance(row):
    uid, source, title, raw_date, status, metadata, xml, _ = row
    meta = json.loads(metadata)
    nd = meta.get("pravogovruNd")
    issuer = simple(meta.get("doc_author_normal_formIPS"))
    kind = meta.get("doc_typeIPS", "") or ""
    number = simple(meta.get("docNumberIPS"))
    current = (official_kind(kind), raw_date, number)
    related = ()
    if hit := BILL.search(title or ""):
        family = f"bill:{hit[1]}"
    elif AMENDMENT.search(title or ""):
        found = tuple(dict.fromkeys((official_kind(m["kind"]), m["date"], simple(m["number"]))
                                    for m in ACT_REF.finditer(title)))
        related = found
        # A dated unique root in the title is retained as a family candidate. Its legal effect is unverified.
        family = ("act:" + "|".join(found[0])) if len(found) == 1 else "unresolved:" + uid
    elif all(current) and number not in ("nan", "б/н"):
        family = "act:" + "|".join(current)
    else:
        family = "title:" + simple(title) if title else "archive:" + uid
    return {"id": uid, "url": source, "title": title, "date": raw_date, "edition": status,
            "kind": kind, "issuer": issuer, "number": number, "nd": nd, "xml_sha256": xml,
            "family": family, "family_links_candidates": related, "archive_locator": meta.get("archive_locator"),
            "revision_scope": "archive_original_only"}


def parse_structure(text):
    found, active_article = [], None
    for hit in SECTION.finditer(text):
        label, number, numeric = hit.groups()
        if label:
            level = label.casefold()
            if level == "статья":
                active_article = number
            if level in ("глава", "раздел", "подраздел"):
                active_article = None
        else:
            marker = hit.group().strip()
            level = "подпункт" if marker.endswith(")") else "числовой_элемент"
            number = numeric
        found.append([hit.start(), number, level, active_article])
    return [[start, found[i+1][0] if i+1<len(found) else len(text), number, level, article]
            for i,(start,number,level,article) in enumerate(found)]


def candidates(text, meta):
    if (meta["edition"] != "original_only" or not meta["nd"] or not meta["url"] or
            not meta["url"].endswith("nd="+str(meta["nd"])) or not meta["xml_sha256"]):
        return
    issuer, title = meta["issuer"], meta["title"] or ""
    if meta["family"].startswith("unresolved:") or AMENDMENT.search(title):
        return
    is_duma = "государственн" in issuer and "дума" in issuer
    bill = meta["family"].startswith("bill:") or "проекте федерального закона" in title.casefold()
    seen = set()
    for line in PARAGRAPH.finditer(text):
        quote = line["quote"]
        if "<" in quote or "[" in quote or len(quote) > 410 or quote.startswith(("«", '"')):
            continue
        flags = {name for name, patt in MASKS.items() if patt.search(quote)}
        for rule, pattern in RULES.items():
            hit = pattern.fullmatch(quote)
            if hit is None or rule in seen or ((is_duma or bill) and rule!="first_reading"):
                continue
            if rule == "first_reading" and not is_duma:
                continue
            if rule == "exclusive_condition" and ("exception" in flags or re.search(r"\b(?:или|иные)\b",hit["condition"],re.I)):
                continue
            seen.add(rule)
            yield rule, line.span("quote"), hit.groupdict()
        if is_duma or bill or "numeric_threshold" in seen or flags & {"reference", "exception", "revision"}:
            continue
        hits = list(THRESHOLD.finditer(quote))
        if len(hits) != 1 or len(quote) > 320:
            continue
        hit = hits[0]
        if re.search(r"\b(?:или|либо|однако|после исключения)\b",quote,re.I):
            continue
        seen.add("numeric_threshold")
        yield "numeric_threshold", line.span("quote"), hit.groupdict()


def make_example(text, meta, rule, span, params):
    quote = text[slice(*span)]
    number = sha256((meta["id"]+rule).encode()).digest()[0]
    reverse = bool(number % 2)
    if rule == "commencement_date":
        when = date(int(params["year"]), MONTHS.index(params["month"].lower())+1, int(params["day"]))
        before, after = when-timedelta(days=1+number%17), when+timedelta(days=1+number%13)
        a,b = (after,before) if reverse else (before,after)
        facts = {"start": when.isoformat(), "event_a": a.isoformat(), "event_b": b.isoformat()}
        flags = [value>=when for value in (a,b)]
        q = f"По этой архивной формулировке сравните события А ({a:%d.%m.%Y}) и Б ({b:%d.%m.%Y}). Для каждого укажите, наступил ли установленный актом момент вступления в силу."
        answer = f"А: {'да' if flags[0] else 'нет'}. Б: {'да' if flags[1] else 'нет'}. Отрывок указывает {when:%d.%m.%Y}."
        checks = {"a": flags[0], "b": flags[1]}
    elif rule == "commencement_publication":
        other = datetime.strptime(meta["date"], "%d.%m.%Y").date()
        when = other+timedelta(days=1+number%14)
        status = "Б" if reverse else "А"
        facts = {"hypothetical_publication": when.isoformat(), "earlier_date": other.isoformat(),
                 "known_publication_variant": status}
        q = (f"Рассмотрите два варианта. В варианте {status} официальное опубликование состоялось {when:%d.%m.%Y}, "
             f"а подписание — {other:%d.%m.%Y}. В другом варианте известна лишь дата подписания {other:%d.%m.%Y}. "
             "По отрывку назовите дату вступления для каждого варианта или укажите, какой факт отсутствует.")
        answer = (f"Вариант {status}: {when:%d.%m.%Y}. В другом варианте точную дату установить нельзя без даты "
                  "официального опубликования. Дата подписания сама по себе её не заменяет.")
        checks = {"date_known": when.isoformat(), "other": "publication_date_missing"}
    elif rule == "numeric_threshold":
        limit = int(params["number"])
        upper = params["op"].lower()=="более"
        other = limit+1+number%7 if upper else max(0,limit-1-number%7)
        a,b=(other,limit) if reverse else (limit,other)
        flags = [value <= limit if upper else value >= limit for value in (a,b)]
        marker = f"не {params['op']} {limit} {params['unit']}"
        q = (f"Проверьте именно предел «{marker}». Вариант А — {a}, вариант Б — {b}, единицы те же. "
             "Какой вариант укладывается в этот предел? Остальные условия не установлены.")
        answer = (f"А {'соответствует' if flags[0] else 'выходит за предел'}. Б {'соответствует' if flags[1] else 'выходит за предел'}. "
                  f"Значение {limit} включено в допустимый предел «не {params['op']}».")
        facts = {"a": a, "b": b, "limit": limit, "unit": params["unit"], "comparison": "<=" if upper else ">="}
        checks = {"a": flags[0], "b": flags[1]}
    elif rule == "exclusive_condition":
        q = ("Одно лицо выполнило необходимое условие из отрывка, другое — нет. "
             "Назовите это условие. Какой вариант прямо исключён, а для какого лишь выполнено указанное необходимое условие?")
        condition = params["condition"]
        answer = (f"Названное условие: «{condition}». Вариант без этого условия исключён приведённым правилом. "
                  "При наличии условия выполнено только указанное необходимое требование. Для окончательного вывода может понадобиться остальной текст.")
        facts = {"condition": condition, "action": params["action"]}
        checks = {"condition_absent": "excluded", "condition_present": "necessary_condition_only"}
    else:
        obj = params["object"]
        facts = {"object": obj}
        if rule == "approval":
            q = "Документ характеризуют как поручение подготовить материал. Какое действие на самом деле закреплено в этой выдержке и в отношении какого материала?"
            answer = f"Выдержка предписывает утверждение материала «{obj}». Это формулировка об утверждении."
            checks = {"effect": "approval"}
        elif rule == "repeal":
            q = ("Что предписано этим пунктом? Укажите объект в точности по выдержке, сохранив ограничение на отдельные "
                 "положения, если оно упомянуто. Указана ли дата, с которой действует именно это предписание?")
            answer = f"В ней предписано признать утратившим силу следующий объект: «{obj}». Отдельная дата прекращения действия из приведённого предписания не следует."
            checks = {"effect": "repeal_directive", "effective_date": "not_in_clause"}
        else:
            q = "Из выдержки сделали вывод об окончательном принятии федерального закона. Какую стадию и какой объект на самом деле называет постановление?"
            answer = f"Указана стадия первого чтения. Объект — «{obj}». Выдержка не подтверждает окончательное принятие закона."
            checks = {"effect": "first_reading"}
    return meta | {"record_id": f"{meta['id']}:{rule}", "rule": rule, "tier": "SILVER",
                   "document": quote, "question": q, "answer": answer+"\n\n"+quote, "quote": quote,
                   "offsets": list(span), "text_sha256": sha256(text.encode()).hexdigest(),
                   "facts": facts, "checks": checks, "annotation": "source-scoped deterministic verification; no expert certification"}


def select_rows(db, args):
    stats = Counter()
    flags_count = Counter()
    offers = defaultdict(list)
    index_path = args.output / "structure.jsonl.gz"
    sql = """SELECT id,source,title,date,status,metadata_json,xml_sha256,text_zlib FROM documents"""
    with gzip.open(index_path, "wt", encoding="utf-8", compresslevel=2) as writer:
        for record in db.execute(sql):
            stats["archive_rows"] += 1
            if not record[-1]:
                stats["missing_text"] += 1
                continue
            try:
                meta = provenance(record)
                text = zlib.decompress(record[-1]).decode("utf-8")
            except (ValueError,zlib.error):
                stats["unreadable"] += 1
                continue
            structure = parse_structure(text)
            flags = [kind for kind,patt in MASKS.items() if patt.search(text)]
            flags_count.update(flags)
            stats["structured_elements"] += len(structure)
            candidate_families = []
            if meta["url"] not in args.protected:
                for rule, span, params in candidates(text, meta):
                    try:
                        example = make_example(text, meta, rule, span, params)
                    except (ValueError,OverflowError):
                        stats["invalid_candidate_dates"] += 1
                        continue
                    candidate_families.append(rule)
                    score = int(sha256(example["record_id"].encode()).hexdigest(),16)
                    # Preserve diverse act types, with a bounded reservoir for each rule.
                    queue = offers[rule, meta["kind"]]
                    item = (-score, example["record_id"], example)
                    if len(queue) < 280:
                        heapq.heappush(queue, item)
                    else:
                        heapq.heappushpop(queue, item)
            stats["qualified_rule_offers"] += len(candidate_families)
            writer.write(json.dumps({"id":meta["id"], "f":meta["family"], "rel":meta["family_links_candidates"],
                                     "s":structure,"flags":flags,"r":candidate_families,"tier":"BRONZE_document_index"},ensure_ascii=False,separators=(",", ":"))+"\n")
    return stats, flags_count, offers


def partitions(offers):
    picked, family, source, texts, qa_keys = defaultdict(list), set(), set(), set(), set()
    queues = defaultdict(list)
    for (rule, kind), queue in sorted(offers.items()):
        queues[rule].append(iter(row for _,_,row in sorted(queue,reverse=True)))

    def take(name, rule, goal):
        chosen = 0
        active = queues[rule]
        while active and chosen < goal:
            remaining = []
            for slot, members in enumerate(active):
                row = next(members, None)
                if row is None:
                    continue
                remaining.append(members)
                content = (simple(row["question"]),simple(row["document"]),simple(row["answer"]))
                if row["family"] in family or row["id"] in source or row["text_sha256"] in texts or content in qa_keys:
                    continue
                qa_keys.add(content)
                family.add(row["family"])
                source.add(row["id"])
                texts.add(row["text_sha256"])
                picked[name].append(row)
                chosen += 1
                if chosen >= goal:
                    remaining.extend(active[slot+1:])
                    break
            active = remaining
        queues[rule] = active
        return chosen

    for name,count in (("dev",64),("test",64),("train",500)):
        goals = {rule:round(weight*count/500) for rule,weight in SILVER_WEIGHTS.items()}
        for rule, goal in goals.items():
            take(name,rule,goal)
        while len(picked[name]) < count:
            counts = Counter(row["rule"] for row in picked[name])
            rules = sorted(goals,key=lambda rule:(counts[rule]-goals[rule],rule))
            if not any(take(name,rule,1) for rule in rules if counts[rule] < max(goals[rule]+10,4)):
                break
    return picked


def write_jsonl(path, entries):
    with path.open("w",encoding="utf-8") as stream:
        for item in entries:
            stream.write(json.dumps(item, ensure_ascii=False)+"\n")


def validate_record(db, row):
    found, = db.execute("SELECT text_zlib FROM documents WHERE id=?", (row["id"],)).fetchone()
    text = zlib.decompress(found).decode("utf-8")
    if sha256(text.encode()).hexdigest() != row["text_sha256"] or text[slice(*row["offsets"])] != row["quote"]:
        raise ValueError(f"{row['id']} source identity or literal quote changed")
    rule, facts, expected = row["rule"], row["facts"], row["checks"]
    if rule == "commencement_date":
        assert {k:date.fromisoformat(facts["event_"+k])>=date.fromisoformat(facts["start"]) for k in ("a","b")} == expected
        assert expected["a"] != expected["b"]
    elif rule == "numeric_threshold":
        limit=facts["limit"]
        diff = {k:facts[k]-limit for k in ("a","b")}
        assert {k: x * (1 if facts["comparison"]=="<=" else -1)<=0 for k,x in diff.items()} == expected
        assert 0 in diff.values() and expected["a"] != expected["b"]
    elif rule == "exclusive_condition":
        assert "допускается только" in row["quote"].lower() and facts["condition"] in row["quote"]
        assert expected["condition_present"] == "necessary_condition_only"
    elif rule == "commencement_publication":
        assert "официального опубликования" in row["quote"].lower() and expected["other"] == "publication_date_missing"
        assert facts["hypothetical_publication"] == expected["date_known"] and facts["earlier_date"] < expected["date_known"]
    else:
        anchor, effect = {"approval":("утвердить","approval"),"repeal":("признать утративш","repeal_directive"),
                          "first_reading":("принять в первом чтении","first_reading")}[rule]
        assert anchor in row["quote"].lower() and facts["object"] in row["quote"] and expected["effect"] == effect


def run(args):
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    args.protected = set()
    for path in args.protect:
        for line in path.read_text().splitlines():
            item=json.loads(line)
            args.protected.update(value for key in ("source","url") if isinstance(value:=item.get(key),str))
    with sqlite3.connect(args.database.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        stats, flags, offers = select_rows(db,args)
        picked = partitions(offers)
        for name, rows in picked.items():
            for row in rows:
                validate_record(db,row)
            write_jsonl(args.output/f"{name}.jsonl",rows)
    summary = {"archive":stats,"detected_document_features":flags,"excluded_source_urls":len(args.protected),
               "splits":{name:{"count":len(rows),"rules":Counter(row["rule"] for row in rows),
                                "act_types":Counter(row["kind"] for row in rows)}
                         for name,rows in picked.items()},
               "gold":0,"tier":"SILVER","remarks":"Structured historical excerpt tasks. Current validity and non-local exceptions are unverified.",
               "seconds":time.monotonic()-started}
    for path in sorted(args.output.glob("*.jsonl")):
        summary["splits"][path.stem]["sha256"]=sha256(path.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for item in ("database","output","report"):
        cli.add_argument(item,type=Path)
    cli.add_argument("--protect",nargs="*",type=Path,default=[])
    run(cli.parse_args())
