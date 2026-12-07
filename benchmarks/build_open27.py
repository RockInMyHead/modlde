"""Fresh primary-source tasks for free quotation and scoped legal interpretation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import zlib

from benchmarks.build_evidence import AMENDMENT, PRIVATE, fold, shingles

SEED=281219
RULE=re.compile(r"\b(?:не вправе|вправе|обязан(?:а|ы)?|запрещается|не допускается|допускается|не подлежит|подлежит)\b",re.I)
CATEGORIES={
    "не вправе":"prohibition","запрещается":"prohibition","не допускается":"prohibition",
    "вправе":"permission","допускается":"permission","обязан":"obligation",
    "обязана":"obligation","обязаны":"obligation","подлежит":"obligation",
    "не подлежит":"exclusion",
}
DESCRIPTIONS={
    "prohibition":"Формулировка запрещает указанное действие.",
    "permission":"Формулировка разрешает указанное действие.",
    "obligation":"Формулировка устанавливает обязательность указанного действия.",
    "exclusion":"Формулировка исключает указанное действие.",
}
OPPOSITE={"permission":"obligation","obligation":"permission","prohibition":"permission","exclusion":"obligation"}


def excluded(paths):
    fields={key:set() for key in ("ids","urls","families")}
    for path in paths:
        for line in path.read_text().splitlines():
            row=json.loads(line)
            fields["ids"].add(row.get("document_id"))
            fields["urls"].add(row.get("url") or row.get("source"))
            fields["families"].add(fold(row.get("family") or row.get("document_family") or ""))
    return fields


def excerpt(records,rng):
    matches=[]
    for match in re.finditer(r"[^\n]+",records):
        text=match[0].strip()
        if not (70<=len(text)<=225 and text.endswith((".", ";")) and not PRIVATE.search(text)):
            continue
        if not re.match(r"[А-ЯЁа-яё0-9]",text) or text.count(".")>3:
            continue
        rules=list(RULE.finditer(text))
        if len(rules)>1:
            continue
        edge=match.start()+len(match[0])-len(match[0].lstrip())
        next_line=records.rfind("\n",max(0,match.start()-170),max(0,match.start()-1))
        stop=records.find("\n",match.end()+1,match.end()+140)
        start=match.start() if next_line<0 else next_line+1
        end=match.end() if stop<0 else stop
        local=records[start:end]
        if len(local)>420 or PRIVATE.search(local):
            continue
        matches.append((text,local,edge,rules[0][0].casefold() if rules else None))
    rng.shuffle(matches)
    return matches


def make_record(bucket, identity, title, source, date, data, fragment, kind):
    quote,context,start,marker=fragment
    base=dict(
        id=identity, family=fold(title), title=title, document_id=identity, url=source,
        date=date, source_sha256=hashlib.sha256(data).hexdigest(),
        source_scope="historic_original_publication", quote=quote, context=context,
        quote_start=start, quote_end=start+len(quote), split=bucket,
        reference_review="verified_against_archive_text",
    )
    if kind=="free_quote":
        beginning=" ".join(quote.split()[:5])
        return base | dict(category=kind, question=f"Дословно выпиши пункт, который начинается так: «{beginning}».",
                           target=quote,foil="В приведённой выдержке такого пункта нет.")
    style=CATEGORIES[marker]
    present=DESCRIPTIONS[style]
    contradicted=DESCRIPTIONS[OPPOSITE[style]]
    if kind=="insufficiency":
        return base | dict(category=kind,question="Можно ли только из этого исторического фрагмента установить, действует ли правило сегодня? Обоснуй.",
                           target="По одной архивной выдержке нельзя установить действующую редакцию. Нужны данные о последующих изменениях и действии нормы.",
                           foil="Правило действует сегодня в приведённой редакции, так как его текст есть в архиве.")
    question=("Сформулируй юридический эффект именно в выбранном фрагменте. "
              f"Фрагмент начинается так: «{' '.join(quote.split()[:5])}». "
              "Различи право, обязанность, запрет и исключение. Добавь дословную опору.")
    return base | dict(category=kind, question=question, effect=style, target=present+"\n"+quote, foil=contradicted+"\n"+quote)


def build(database,target,provenance):
    seen=excluded(provenance)
    taken_ids,taken_urls,families=seen["ids"],seen["urls"],seen["families"]
    rng=random.Random(SEED)
    by_split={"train":[], "dev":[], "test":[], "free_quote":[], "analysis_extension":[]}
    wanted={"train":32,"dev":12,"test":24,"free_quote":300,"analysis_extension":80}
    grams=[]
    target.mkdir(parents=True,exist_ok=False)
    with sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True) as db:
        ids=[row[0] for row in db.execute(
            "select id from documents where status='original_only' and length(text_zlib) between 420 and 60000 order by id")]
        rng.shuffle(ids)
        for doc in ids:
            if doc in taken_ids:
                continue
            title,source,date,packed=db.execute("select title,source,date,text_zlib from documents where id=?",(doc,)).fetchone()
            family=fold(title)
            if not (family and date and source.startswith("https://pravo.gov.ru/")) or AMENDMENT.search(title) or family in families or source in taken_urls:
                continue
            data=zlib.decompress(packed)
            original=data.decode()
            options=excerpt(original,rng)
            if not options:
                continue
            open_bucket=next((key for key in ("test","dev","train","analysis_extension") if len(by_split[key])<wanted[key]),None)
            if open_bucket and (v:=next((item for item in options if item[3]),None)):
                index=len(by_split[open_bucket])
                chosen=open_bucket
                kind=("analysis","analysis","insufficiency","free_quote")[index%4] if open_bucket!="analysis_extension" else "analysis"
            elif len(by_split["free_quote"])<wanted["free_quote"]:
                chosen="free_quote"
                kind="free_quote"
                v=options[0]
            else:
                continue
            signature=shingles(v[0])
            if not signature or any(len(signature&other)/len(signature|other)>=.64 for other in grams):
                continue
            grams.append(signature)
            record=make_record(chosen,doc,title,source,date,data,v,kind)
            assert original[record["quote_start"]:record["quote_end"]]==record["quote"]
            by_split[chosen].append(record)
            families.add(family)
            taken_urls.add(source)
            if all(len(by_split[key])==size for key,size in wanted.items()):
                break
    assert {key:len(rows) for key,rows in by_split.items()}==wanted
    manifest={"seed":SEED,"database":database.name,
              "prior_files":[{"name":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in provenance],
              "method":"exclusive normalized title and URL across splits, near-duplicate quote shingle filter"}
    for key,rows in by_split.items():
        path=target/(key+".jsonl")
        with path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row,ensure_ascii=False)+"\n")
        manifest[key]={"count":len(rows),"categories":dict(Counter(row["category"] for row in rows)),
                       "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    (target/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(manifest,ensure_ascii=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("database",type=Path)
    cli.add_argument("target",type=Path)
    cli.add_argument("--exclude",type=Path,action="append",default=[])
    args=cli.parse_args()
    build(args.database,args.target,args.exclude)
