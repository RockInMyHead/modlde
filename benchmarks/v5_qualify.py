"""Conservatively recheck archive proposals and reserve disjoint SILVER families."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path
import re
import sqlite3
import zlib

from benchmarks.v5_data_engine import (ACT_REF, DATE, MONTHS, SILVER_WEIGHTS, THRESHOLD, candidates, make_example, official_kind, partitions, simple,
                                       provenance, validate_record, write_jsonl)


EFFECTIVE_QUALIFIER = re.compile(r"\b(?:со дня|с даты|с момента|со вступления|с вступления|по истечении|"
                                 r"через|одновременно|за исключением|при условии|с\s+\d{1,2}\s+(?:"
                                 + "|".join(MONTHS)+r"))\b", re.I)
OTHER_COMMENCEMENT = re.compile(r"\b(?:вступа\w+ в силу|ввод\w+ в действие)\b", re.I)
EXCLUSIONS = re.compile(r"\b(?:за исключением|кроме случая|не распространяется|если иное)\b", re.I)
ORIGINATING_TYPES = {"Закон","Федеральный закон","Федеральный конституционный закон","Указ","Приказ",
                     "Постановление","Постановление Правления","Распоряжение"}
REPUBLICATION = re.compile(r"\b(?:направляет для сведения|направляем для (?:сведения|использования)|"
                           r"доводит до (?:вашего )?сведения|текст публикуется по|приводится текст)\b",re.I)
NORMATIVE = re.compile(r"\b(?:подлежит|должн\w+|устанавлива\w+|предоставля\w+|предельн\w+|"
                       r"представля\w+|выплачива\w+|перечисля\w+|применя\w+|ограничива\w+|"
                       r"минимальн\w+|максимальн\w+|срок подачи|обязаны)\b",re.I)
FLEXIBLE = re.compile(r"\b(?:как правило|рекоменд\w+|целесообразно|предлага\w+|полагаю|"
                      r"примерно|порядка)\b",re.I)
FOOTNOTE = re.compile(r"^[ \t]*(?:\d{1,2}\)|\(\d{1,2}\)|\*+)\s*"
                      r"(?:постановлени\w+|федеральн\w+ закон\w*|приказ\w*|собрание законодательств)",re.I)
MEASURE = re.compile(r"(?<!\w)\d+(?:[,.]\d+)?\s*(?:(?:календарн\w*|рабоч\w*|банковск\w*)\s+)?"
                     r"(?:день|дня|дней|суток|сутки|лет|год\w*|час\w*|месяц\w*|процент\w*|%|рубл\w*|копе\w*)(?!\w)", re.I)
EXPIRED = re.compile(r"(?m)^[ \t]*(?:№|N)\s*\d+\s*(?:утратил силу|отменен)", re.I)
SELECT = "SELECT id,source,title,date,status,metadata_json,xml_sha256,text_zlib FROM documents WHERE id=?"
REVISION_ACTION = re.compile(r"\b(?:признать утративш\w+ силу|внести изменения в|изложить в следующей редакции)\b",re.I)
REF_DATE = DATE.removesuffix(r"\s*г(?:ода|\.)?")
ACT_WORD_DATE = re.compile(r"(?P<kind>федеральн\w+\s+(?:конституционн\w+\s+)?закон\w*|приказ\w*|"
                           r"постановлени\w*|указ\w*|распоряжени\w*)[^\n;«]{0,85}?\bот\s+"
                           +REF_DATE+r"(?:\s*(?:года|г\.))?\s+(?:№|N)\s*(?P<number>\d+(?:-[А-ЯA-Z\d]+)?)",re.I)


def lineage_links(text):
    for change in REVISION_ACTION.finditer(text):
        end = text.find("\n",change.start())
        if end<0:
            end=len(text)
        segment = text[change.start():min(max(end,change.start()+130),change.start()+900)]
        for ref in ACT_REF.finditer(segment):
            yield "act:"+"|".join((official_kind(ref["kind"]),ref["date"],simple(ref["number"])))
        for ref in ACT_WORD_DATE.finditer(segment):
            try:
                accepted = date(int(ref["year"]),MONTHS.index(ref["month"].lower())+1,int(ref["day"]))
            except ValueError:
                continue
            yield "act:"+"|".join((official_kind(ref["kind"]),accepted.strftime("%d.%m.%Y"),simple(ref["number"])))


def linked_roots(graph):
    roots={}
    def find(key):
        if key not in roots:
            roots[key]=key
        while roots[key]!=key:
            roots[key]=roots[roots[key]]
            key=roots[key]
        return key
    for source,related in graph.items():
        for target in related:
            a,b=find(source),find(target)
            first,second=sorted((a,b))
            roots[second]=first
    return find



def rows(path):
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def protected_families(db, paths):
    urls, family, text_hash, ids = set(), set(), set(), set()
    for path in paths:
        for record in rows(path):
            for key in ("source", "url"):
                value = record.get(key)
                if isinstance(value,str):
                    urls.add(value)
            if value := record.get("source_sha256"):
                text_hash.add(value)
            if value := record.get("id"):
                ids.add(value)
    if urls:
        placeholders = ",".join("?" for _ in urls)
        query = SELECT.replace("WHERE id=?", f"WHERE source IN ({placeholders})")
        for record in db.execute(query, sorted(urls)):
            family.add(provenance(record)["family"])
    return urls,family,text_hash,ids


def conservative_scope(text,row):
    if row["kind"] not in ORIGINATING_TYPES:
        return "non_originating_document_type"
    start,end=row["offsets"]
    clause=text[start:end]
    rule=row["rule"]
    if REPUBLICATION.search(text[:min(2400,len(text))]):
        return "republication_or_forwarding_context"
    if EXPIRED.search(text[:min(2000,len(text))]):
        return "explicit_expiry_editorial_header"
    if rule=="repeal":
        if EFFECTIVE_QUALIFIER.search(row["facts"]["object"]):
            return "repeal_clause_has_possible_effective_date_or_exception"
        if OTHER_COMMENCEMENT.search(text[end:end+500]):
            return "nearby_effective_date_for_repeal"
    if rule=="numeric_threshold":
        if not NORMATIVE.search(clause) or FLEXIBLE.search(clause) or FOOTNOTE.search(clause):
            return "descriptive_advisory_or_footnoted_threshold"
        if sum(1 for _ in MEASURE.finditer(clause)) != 1:
            return "compound_limit_or_alternative_in_same_excerpt"
        adjacent = text[max(0,start-300):start]+"\n"+text[end:end+300]
        if any(m["unit"].lower()==row["facts"]["unit"].lower() for m in THRESHOLD.finditer(adjacent)):
            return "more_than_one_nearby_limit_in_same_units"
    if rule=="exclusive_condition":
        if re.search(r"\bне\s+допускается\b",clause,re.I):
            return "scope_of_negation"
        if re.search(r"\b(?:при отсутствии|по общему правилу|при наличии согласия|при наличии письменного)\b",
                     text[max(start-650,0):start],re.I):
            return "contextual_alternative_to_the_exclusive_condition"
    if rule.startswith("commencement_"):
        side=text[max(0,start-440):start]+"\n"+text[end:end+480]
        if OTHER_COMMENCEMENT.search(side) or EXCLUSIONS.search(side):
            return "nearby_transition_or_exception"
    if rule=="commencement_date":
        when=re.search(DATE,clause,re.I)
        if not when:
            return "missing_literal_effective_date"
        literal=date(int(when["year"]),MONTHS.index(when["month"].lower())+1,int(when["day"])).isoformat()
        if literal!=row["facts"]["start"]:
            return "literal_effective_date_does_not_match_fact"
    return None


def main(args):
    with sqlite3.connect(args.database.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        urls,families,hashes,ids=protected_families(db,args.protect)
        raw_counts, rejected, reservoirs = Counter(), Counter(), defaultdict(list)
        default_reservoir, numeric_reservoir = 700, 1200
        ranking=defaultdict(list)
        with gzip.open(args.index,"rt",encoding="utf-8") as index:
            for line in index:
                row=json.loads(line)
                if row["f"] in families or row["id"] in ids:
                    rejected["protected_family_or_record"]+=1
                    continue
                for rule in row["r"]:
                    raw_counts[rule]+=1
                    heap=ranking[rule]
                    limit = numeric_reservoir if rule == "numeric_threshold" else default_reservoir
                    score=int(sha256(("qual:"+row["id"]).encode()).hexdigest(),16)
                    item=(-score,row["id"])
                    if len(heap)<limit:
                        heapq.heappush(heap,item)
                    else:
                        heapq.heappushpop(heap,item)
        by_source=defaultdict(set)
        all_edges=defaultdict(set)
        for rule,heap in ranking.items():
            for _,uid in heap:
                by_source[uid].add(rule)
        for uid, expected in by_source.items():
            record=db.execute(SELECT,(uid,)).fetchone()
            text=zlib.decompress(record[-1]).decode("utf-8")
            meta=provenance(record)
            all_edges[meta["family"]].update(lineage_links(text))
            for rule,span,params in candidates(text,meta):
                if rule not in expected:
                    continue
                row=make_example(text,meta,rule,span,params)
                if row["url"] in urls or row["family"] in families or row["text_sha256"] in hashes:
                    rejected["protected_source_or_text"]+=1
                    continue
                error=conservative_scope(text,row)
                if error:
                    rejected[error]+=1
                    continue
                validate_record(db,row)
                score=int(sha256(row["record_id"].encode()).hexdigest(),16)
                reservoirs[rule,meta["kind"]].append((-score,row["record_id"],row))
    canonical=linked_roots(all_edges)
    disallowed={canonical(family) for family in families}
    safe=defaultdict(list)
    for cohort, entries in reservoirs.items():
        for score,key,row in entries:
            family=canonical(row["family"])
            if family in disallowed:
                rejected["connected_to_protected_lineage"]+=1
                continue
            safe[cohort].append((score,key,row | {"archive_family":row["family"],"family":family}))
    picked=partitions(safe)
    args.output.mkdir(parents=True,exist_ok=False)
    sample=[]
    for part in ("train","dev","test"):
        entries=picked[part]
        write_jsonl(args.output/f"{part}.jsonl",entries)
        for rule in SILVER_WEIGHTS:
            options=[row for row in entries if row["rule"]==rule]
            if options and part!="test":
                sample.extend(sorted(options,key=lambda row:sha256(("audit:"+row["record_id"]).encode()).digest())[:2])
    write_jsonl(args.output/"review-sample.jsonl",sample)
    proof={
        "index_source":str(args.index),
        "reservoir_limits":{"default":default_reservoir,"numeric_threshold":numeric_reservoir},
        "raw_candidates":raw_counts,"screen_rejections":rejected,
        "distinct_selected_families":sum(len(items) for items in picked.values()),
        "detected_lineage_edges":sum(len(edges) for edges in all_edges.values()),
        "protected_urls":len(urls),"protected_families":len(families),"gold":0,
        "partitions":{part:{"count":len(items),"rules":Counter(row["rule"] for row in items),
                            "sha256":sha256((args.output/f"{part}.jsonl").read_bytes()).hexdigest()}
                      for part,items in picked.items()},
        "qualification":"SILVER; historical excerpt with verified provenance and limited rule semantics",
        "scope":"No professional expert certification and no current-law validation",
        "ready_to_scale":False,
    }
    args.report.write_text(json.dumps(proof,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(proof,ensure_ascii=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("database","index","output","report"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--protect",nargs="*",type=Path,default=[])
    main(cli.parse_args())
