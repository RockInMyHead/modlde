"""Build four evidence outcomes from unchanged prompts and different archived extracts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.v5_data_engine import THRESHOLD, write_jsonl


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def identity(row):
    return row.get("archive_family",row["family"])


def build(args):
    source=args.d2.read_bytes()
    if sha256(source).hexdigest()!=json.loads(args.manifest.read_text())["sha256"]:
        raise ValueError("D2 differs from its manifest")
    protected={value for path in args.protect for row in rows(path)
               for value in (row["family"],identity(row))}
    pool=defaultdict(list)
    alternatives=[]
    for row in rows(args.d2):
        if identity(row) in protected or row["family"] in protected:
            continue
        if row["rule"]=="numeric_threshold":
            facts=row["facts"]
            pool[facts["unit"],facts["comparison"]].append(row)
        else:
            alternatives.append(row)
    grouped=[]
    used=set()
    hard_count=0
    for (unit,comparison),candidates in sorted(pool.items()):
        by_limit=defaultdict(list)
        for row in candidates:
            by_limit[row["facts"]["limit"]].append(row)
        while len(by_limit)>=3:
            limits=sorted(by_limit)
            low,mid,high=limits[0],limits[len(limits)//2],limits[-1]
            if unit=="процентов" and not 0<=low<mid<high<=100:
                break
            trio=[by_limit[bound][0] for bound in (low,mid,high)]
            for bound in (low,mid,high):
                by_limit[bound].pop(0)
                if not by_limit[bound]:
                    del by_limit[bound]
            if any(identity(row) in used for row in trio) or len({identity(row) for row in trio})!=3:
                continue
            upper=comparison=="<="
            expected="более" if upper else "менее"
            opposite=pool.get((unit,">=" if upper else "<="),())
            in_trio={identity(row) for row in trio}
            hard=[row for row in opposite if identity(row) not in used|in_trio
                  and row["kind"]==trio[1]["kind"]
                  and all(hit["op"].lower()!=expected or hit["unit"].lower()!=unit
                          for hit in THRESHOLD.finditer(row["document"]))]
            same_unit=re.compile(rf"\b{re.escape(unit)}\b",re.I)
            eligible=hard or [row for row in alternatives if identity(row) not in used
                              and row["kind"]==trio[1]["kind"] and not same_unit.search(row["document"])]
            if not eligible:
                continue
            hard_count+=bool(hard)
            missing=min(eligible,key=lambda row:abs(len(row["document"])-len(trio[1]["document"])))
            a,b=(mid,mid+1) if upper else (mid-1,mid)
            bound_name="максимуму" if upper else "минимуму"
            question=(f"Проверяемые значения А и Б равны {a} и {b}. Единица измерения — {unit}. "
                      f"Проверь каждое утверждение только по прямо указанному числовому {bound_name} "
                      "в выдержке. Если такой границы для указанных единиц нет, сведений недостаточно.")
            claim="Значение А отвечает числовому условию отрывка. Значение Б также отвечает этому условию."
            labels=("CONTRADICTED","PARTIALLY_SUPPORTED","SUPPORTED") if upper else (
                "SUPPORTED","PARTIALLY_SUPPORTED","CONTRADICTED")
            outcomes=((False,False),(True,False),(True,True)) if upper else ((True,True),(False,True),(False,False))
            group=sha256("|".join(row["record_id"] for row in (missing,*trio)).encode()).hexdigest()[:16]
            records=[]
            for row,label,(result_a,result_b) in zip((*trio,missing),(*labels,"INSUFFICIENT_EVIDENCE"),
                                                    (*outcomes,(None,None)),strict=True):
                if row["quote"] not in row["document"]:
                    raise ValueError("The archived quote was modified")
                records.append({**{k:row[k] for k in ("record_id","family","url","text_sha256","xml_sha256","offsets",
                                                     "document","quote")},
                                "comparison_group":group,"question":question,"claim":claim,"label":label,
                                "outcomes":{"a":result_a,"b":result_b},
                                "skills_scope":"hypothetical numbers and authentic archived excerpts",
                                "target_unit":unit,"tier":"SILVER"})
                used.add(identity(row))
            grouped.extend(records)
    if not grouped:
        raise ValueError("No matching disjoint archival evidence cohorts")
    grouped.sort(key=lambda row:sha256((row["comparison_group"]+row["label"]).encode()).digest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_jsonl(args.output,grouped)
    counts=Counter(row["label"] for row in grouped)
    report={"scope":"untrained SILVER evidence comparison with identical source-free text per group",
            "rows":len(grouped),"archived_families":len(used),"source_swap_groups":len(grouped)//4,
            "by_label":counts,"source_free_best_possible_accuracy_in_group":.25,
            "same_unit_opposite_bound":hard_count,"model_input_fields":["document","question","claim"],
            "sha256":sha256(args.output.read_bytes()).hexdigest()}
    args.report.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("d2","manifest","output","report"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--protect",nargs="+",type=Path,required=True)
    build(cli.parse_args())
