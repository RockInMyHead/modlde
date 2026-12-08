"""Reserve pairs of real archival bounds that reverse the answer to one unchanged question."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import zlib

from benchmarks.v5_data_engine import candidates, make_example, provenance, simple, validate_record, write_jsonl
from benchmarks.v5_qualify import SELECT, conservative_scope, lineage_links


def files(source):
    for path in source:
        for line in path.read_text().splitlines():
            yield json.loads(line)


def run(args):
    locked=[*files(args.protect)]
    ids={row["id"] if "id" in row else row["record_id"] for row in locked}
    blocked={row.get(k) for row in locked for k in ("family","archive_family") if row.get(k)}
    source_urls={row.get("url") or row.get("source") for row in locked}
    exact_sources={row.get("text_sha256") or row.get("source_sha256") for row in locked}
    quote_keys={simple(row["quote"]) for row in locked if row.get("quote")}
    pool=defaultdict(list)
    seen=set()
    with gzip.open(args.index,"rt",encoding="utf-8") as source, sqlite3.connect(
            args.database.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        for line in source:
            locator=json.loads(line)
            uid=locator["id"]
            if uid in ids or "numeric_threshold" not in locator["r"] or locator["f"] in blocked:
                continue
            data=db.execute(SELECT,(uid,)).fetchone()
            meta=provenance(data)
            if meta["family"] in blocked or meta["family"] in seen or meta["url"] in source_urls:
                continue
            text=zlib.decompress(data[-1]).decode("utf-8")
            if any(key in blocked for key in lineage_links(text)):
                continue
            for rule,span,match in candidates(text,meta):
                if rule!="numeric_threshold":
                    continue
                row=make_example(text,meta,rule,span,match)
                if conservative_scope(text,row) or row["text_sha256"] in exact_sources or simple(row["quote"]) in quote_keys:
                    continue
                validate_record(db,row)
                facts=row["facts"]
                pool[facts["unit"],facts["comparison"]].append(row)
                seen.add(meta["family"])
                quote_keys.add(simple(row["quote"]))
    pairs=[]
    for (unit,comparison),items in sorted(pool.items()):
        items.sort(key=lambda row:(row["facts"]["limit"],sha256(row["id"].encode()).digest()))
        left,right=0,len(items)-1
        while left<right:
            lo,hi=items[left],items[right]
            low,high=lo["facts"]["limit"],hi["facts"]["limit"]
            if low>=high:
                break
            value=(low+high)//2+(comparison=="<=" and (low+high)//2==low)
            if unit=="процентов" and value>100:
                right-=1
                continue
            pairs.append((unit,comparison,value,lo,hi))
            left+=1
            right-=1
    pairs.sort(key=lambda pair:sha256((pair[3]["id"]+pair[4]["id"]).encode()).digest())
    first="Да, указанное значение входит в закреплённый предел."
    second="Нет, указанное значение выходит за закреплённый предел."
    output=[]
    for index,(unit,comparison,value,lo,hi) in enumerate(pairs[:args.pairs],1):
        question=(f"Проверяемое значение — {value}. Единица измерения — {unit}. "
                  "По предоставленной выдержке определите, входит ли это значение в указанный предел.")
        verdicts=[]
        for row in (lo,hi):
            limit=row["facts"]["limit"]
            within=value<=limit if comparison=="<=" else value>=limit
            verdicts.append(within)
            output.append({"record_id":row["record_id"],"family":f"source-swap-{index:02}",
                           "archive_family":row["family"],"rule":"source_swap_numeric",
                           "document":row["document"],"question":question,"quote":row["quote"],
                           "chosen":first if within else second,"rejected":second if within else first,
                           "literal_bound":limit,"value":value,"within":within,"unit":unit,"source":row["url"],
                           "text_sha256":row["text_sha256"],"xml_sha256":row["xml_sha256"],"offsets":row["offsets"]})
        if verdicts[0]==verdicts[1]:
            raise RuntimeError("The archived bound swap did not change the result")
    if len(output)!=args.pairs*2 or len({r["archive_family"] for r in output})!=len(output):
        raise ValueError(f"{len(output)//2} of {args.pairs} requested independent pairs qualified")
    write_jsonl(args.output,output)
    args.report.write_text(json.dumps({"pairs":args.pairs,"source_families":len(output),
        "sha256":sha256(args.output.read_bytes()).hexdigest(),"identical_question_per_pair":True,
        "excluded_known_families":len(blocked),"scope":"frozen numerical transfer check; actual sources, fixed facts, no weight selection"},indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("database","index","output","report"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--pairs",type=int,default=12)
    cli.add_argument("--protect",nargs="+",type=Path,required=True)
    run(cli.parse_args())
