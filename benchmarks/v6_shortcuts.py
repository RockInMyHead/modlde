"""Audit source-free baselines and construct guarded D2 fact variations."""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.v5_data_engine import write_jsonl
from benchmarks.v5_verify import relative_group_position


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def profile(row):
    return sha256(("v6-d2-scenario/"+row["family"]).encode()).digest()[0] % 4


def reframe(row):
    branch=profile(row)
    case=row["facts"]
    rule=row["rule"]
    if rule=="commencement_date":
        reference=date.fromisoformat(case["start"])
        early=(reference-timedelta(days=1),reference-timedelta(days=4))
        late=(reference,reference+timedelta(days=3))
        a,b=((early[0],late[1]),(late[0],early[1]),early,late)[branch]
        flags=(a>=reference,b>=reference)
        prompt=f"Событие А произошло {a:%d.%m.%Y}, событие Б — {b:%d.%m.%Y}. Для каждого по приведённому акту установите, наступил ли к этой дате момент его вступления в силу."
        conclusion=f"А: {'да' if flags[0] else 'нет'}. Б: {'да' if flags[1] else 'нет'}. Дата из отрывка — {reference:%d.%m.%Y}."
        params=case | {"event_a":a.isoformat(),"event_b":b.isoformat()}
    elif rule=="numeric_threshold":
        bound=case["limit"]
        upper=case["comparison"]=="<="
        inner=(bound,max(0,bound-1) if upper else bound+1)
        outer=(bound+1,bound+2) if upper else (max(0,bound-1),max(0,bound-2))
        if case["unit"]=="процентов":
            inner,outer=([min(value,100) for value in pair] for pair in (inner,outer))
        a,b=((inner[0],outer[1]),(outer[0],inner[1]),inner,outer)[branch]
        test=(lambda value:value<=bound) if upper else (lambda value:value>=bound)
        flags=(test(a),test(b))
        prompt=(f"Вариант А — {a}, вариант Б — {b}. Единица измерения — {case['unit']}. "
                "Укажите по отрывку, какие значения входят в установленный им предел. Остальные условия не установлены.")
        conclusion=(f"А {'укладывается' if flags[0] else 'выходит за предел'}. Б {'укладывается' if flags[1] else 'выходит за предел'}. "
                    f"Применён предел «не {'более' if upper else 'менее'} {bound} {case['unit']}».")
        params=case | {"a":a,"b":b}
    else:
        return row
    return row | {"question":prompt,"answer":conclusion+"\n\n"+row["quote"],"facts":params,"checks":{"a":flags[0],"b":flags[1]},
                  "scenario_scope":"hypothetical fact pair; norm and literal quote retained"}


def s2_audit(records):
    chronology=0
    numeric_disclosed=0
    conditions=Counter()
    groups=defaultdict(Counter)
    for row in records:
        kind=row["rule"]
        if kind=="commencement_date":
            p=row["facts"]
            dates=tuple(date.fromisoformat(p[f"event_{key}"]) for key in ("a","b"))
            orientation=(dates[0]>dates[1])-(dates[0]<dates[1])
            label=tuple(row["checks"][key] for key in ("a","b"))
            chronology+=int(label==(dates[0]>=dates[1],dates[1]>=dates[0]))
            conditions["date"]+=1
            groups[orientation][label]+=1
        if kind=="numeric_threshold":
            p=row["facts"]
            numeric_disclosed+=bool(re.search(rf"не (?:более|менее) {p['limit']}\b",row["question"],re.I))
            conditions["numeric"]+=1
    return {"chronology_only_correct":chronology,"date_rows":conditions["date"],
            "chrono_majority_oracle":sum(c.most_common(1)[0][1] for c in groups.values()),
            "numeric_limit_disclosed_in_question":numeric_disclosed,"numeric_rows":conditions["numeric"]}


def feature(row):
    return relative_group_position(row),min(2,row["question"].count("не указано")-3)


def run(args):
    docs=rows(args.d2)
    improved=[reframe(row) for row in docs]
    if any(row["quote"]!=candidate["quote"] or row["offsets"]!=candidate["offsets"] or
           not candidate["answer"].endswith(candidate["quote"]) for row,candidate in zip(docs,improved,strict=True)):
        raise ValueError("An archived quote was modified in a fact variation")
    aliases=defaultdict(Counter)
    for row in rows(args.strategy/"train-s5.jsonl"):
        aliases[feature(row)][row["label"]]+=1
    classifier={key:counts.most_common(1)[0][0] for key,counts in aliases.items()}
    s5={}
    for split in ("train","dev","test"):
        data=rows(args.strategy/f"{split}-s5.jsonl")
        s5[split]={"count":len(data),"source_free_correct":sum(classifier.get(feature(row))==row["label"] for row in data)}
    args.variant.parent.mkdir(parents=True,exist_ok=True)
    write_jsonl(args.variant,improved)
    audit={"d1_s2":s2_audit(rows(args.d1)),"d2_original":s2_audit(docs),"d2_fact_variations":s2_audit(improved),
           "s5_simple_position_and_null_count_train_only_baseline":s5,"new_s2_variant_sha256":sha256(args.variant.read_bytes()).hexdigest(),
           "scope":"source-free scripted baselines, not a model score; unchanged D1 S2 is used for the matched pilot"}
    args.report.write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("d1","d2","strategy","variant","report"):
        cli.add_argument(key,type=Path)
    run(cli.parse_args())
