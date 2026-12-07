"""Generate traceable closed-document controls for open-form answers."""
import argparse
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sqlite3
import zlib

from benchmarks.build_evidence import AMENDMENT, PRIVATE, fold, shingles
from benchmarks.build_open27 import excerpt, excluded
from benchmarks.build_evidence import mutation

MONTHS={name:i for i,name in enumerate(
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split(),1)}
EFFECTIVE=re.compile(r"\bнастоящ(?:ий федеральный закон|ее постановление|ий указ|ий приказ) вступает в силу с (\d{1,2}) "
                     r"("+"|".join(MONTHS)+r") (\d{4}) года[.]",re.I)
SENSITIVE=re.compile(r"\b(?:секретн\w*|для служебного пользования|личное дело)\b",re.I)
TARGET={"contradiction":200,"insufficiency":200,"original_commencement":100}


def temporal(text):
    hits=list(EFFECTIVE.finditer(text))
    if len(hits)!=1:
        return None
    match=hits[0]
    nearby=text[max(0,match.start()-120):match.end()+260].casefold()
    if any(flag in nearby for flag in ("за исключением","в отношении","распространяет","утратил силу")):
        return None
    try:
        effective=date(int(match[3]),MONTHS[match[2].casefold()],int(match[1]))
    except ValueError:
        return None
    return match[0],match.start(),effective


def make_controls(db_path,data,old_inputs):
    rng=random.Random(27723)
    used=excluded([*old_inputs,*sorted(data.glob("*.jsonl"))])
    data.mkdir(parents=True,exist_ok=True)
    nearby=[]
    splits={key:[] for key in TARGET}
    with sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        ids=[record[0] for record in db.execute(
            "select id from documents where status='original_only' and length(text_zlib) between 420 and 60000 order by id")]
        rng.shuffle(ids)
        for doc in ids:
            if doc in used["ids"]:
                continue
            title,source,published,compressed=db.execute(
                "select title,source,date,text_zlib from documents where id=?",(doc,)).fetchone()
            family=fold(title)
            if not (family and published and source.startswith("https://pravo.gov.ru/")) or AMENDMENT.search(title) or family in used["families"] or source in used["urls"]:
                continue
            raw=zlib.decompress(compressed)
            text=raw.decode()
            if SENSITIVE.search(text):
                continue
            shared=dict(id=doc,document_id=doc,family=family,title=title,url=source,document_date=published,
                        source_sha256=sha256(raw).hexdigest(),source_scope="original_publication_only")
            when=temporal(text) if len(splits["original_commencement"])<TARGET["original_commencement"] else None
            if when:
                literal,left,effective=when
                asked=effective+timedelta(days=rng.choice((-1,0,1)))
                clause=dict(
                    category="original_commencement",context=literal,quote=literal,quote_start=left,
                    quote_end=left+len(literal),
                    question=f"Событие произошло {asked:%d.%m.%Y}. Вступил ли акт к этой дате в силу по приведённому переходному положению исходной редакции? Укажи дату вступления.",
                    reference={"effective_from":effective.isoformat(),"in_force_by_event_under_quoted_clause":asked>=effective})
                chosen="original_commencement"
            else:
                options=excerpt(text,rng)
                if not options:
                    continue
                chosen="contradiction" if len(splits["contradiction"])<=len(splits["insufficiency"]) else "insufficiency"
                if len(splits[chosen])>=TARGET[chosen]:
                    continue
                options=[option for option in options if mutation(option[0])] if chosen=="contradiction" else options
                if not options:
                    continue
                literal,context,left,_=options[0]
                signature=shingles(literal)
                if not signature or any(len(signature&seen)/len(signature|seen)>=.64 for seen in nearby):
                    continue
                nearby.append(signature)
                common=dict(category=chosen,context=context,quote=literal,quote_start=left,quote_end=left+len(literal))
                if chosen=="contradiction":
                    _,altered=mutation(literal)
                    if altered in context or literal in altered:
                        continue
                    statements=[literal,altered]
                    rng.shuffle(statements)
                    clause=common | dict(question=("Укажи конкретное расхождение двух утверждений и дословную опору из выдержки. "
                                                    f"Утверждение А. {statements[0]}\nУтверждение Б. {statements[1]}"),
                                         reference={"supported":"А" if statements[0]==literal else "Б","unsupported_text":altered})
                else:
                    clause=common | dict(question=("Достаточно ли этой выдержки, чтобы доказать вступление закона в силу и его действующую редакцию "
                                                   "на момент события, если дата события не названа? Укажи, какие сведения нужны."),
                                         reference={"insufficient":True,"facts_required":["дата события","дата вступления","редакция на дату события"]})
            record=shared | clause | {"verification":"mechanically_traceable_to_primary_text"}
            assert text[record["quote_start"]:record["quote_end"]]==record["quote"]
            splits[chosen].append(record)
            used["ids"].add(doc)
            used["urls"].add(source)
            used["families"].add(family)
            if all(len(splits[k])==n for k,n in TARGET.items()):
                break
    result={}
    for name,rows in splits.items():
        path=data/(name+".jsonl")
        with path.open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row,ensure_ascii=False)+"\n")
        result[name]={"count":len(rows),"sha256":sha256(path.read_bytes()).hexdigest()}
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("archive",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--exclude",type=Path,action="append",default=[])
    args=cli.parse_args()
    out=make_controls(args.archive,args.data,args.exclude)
    (args.data/"extra-manifest.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(out,ensure_ascii=False))
