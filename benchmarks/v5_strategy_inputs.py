"""Reproducible, source-bound inputs for the next matched training comparisons."""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.v5_data_engine import write_jsonl


CLASSES = ("SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE")
EVIDENCE_GROUPS = ("А", "Б", "В", "Г")
EVIDENCE_TRAIN_FAMILIES = 100


def scenarios(row):
    """Change only the hypothetical facts that determine support for the claim."""
    facts = row["facts"]
    rule = row["rule"]
    reverse = bool(sha256(row["record_id"].encode()).digest()[0] % 2)
    if rule == "commencement_date":
        start = date.fromisoformat(facts["start"])
        after = [start.strftime("%d.%m.%Y"), (start + timedelta(days=2)).strftime("%d.%m.%Y")]
        before = [(start - timedelta(days=i)).strftime("%d.%m.%Y") for i in (1, 3)]
        return ("Дата события", sorted(after, reverse=reverse), sorted(before, reverse=reverse),
                "Укажите по отрывку, наступил ли для каждого события момент вступления акта в силу.",
                "К каждому из двух событий момент вступления в силу уже наступил.",
                "К каждому из двух событий момент вступления в силу ещё не наступил.")
    if rule == "commencement_publication":
        published = date.fromisoformat(facts["hypothetical_publication"])
        alternative = published + timedelta(days=3)
        valid = [published.strftime("%d.%m.%Y"), alternative.strftime("%d.%m.%Y")]
        if reverse:
            valid.reverse()
        return ("Дата официального опубликования", valid, valid[::-1],
                "По отрывку определите дату вступления акта в силу в каждом варианте.",
                f"В варианте А акт вступает в силу {valid[0]}, в варианте Б — {valid[1]}.",
                f"В варианте А акт вступает в силу {valid[1]}, в варианте Б — {valid[0]}.")
    if rule == "numeric_threshold":
        bound = facts["limit"]
        direction = -1 if facts["comparison"] == "<=" else 1
        if bound == 0 and direction == 1:
            return None
        ceiling = 100 if facts["unit"].lower() == "процентов" else None
        if ceiling is not None and bound >= ceiling and direction == -1:
            return None
        within = (bound, max(0, bound+direction))
        outside = (max(0, bound-direction), max(0, bound-2*direction))
        if ceiling is not None:
            within, outside = ([min(number, ceiling) for number in values] for values in (within, outside))
        within, outside = ([str(n) for n in sorted(values, reverse=reverse)] for values in (within, outside))
        return (f"Проверяемое значение ({facts['unit']})", within, outside,
                "Определите, укладывается ли каждое значение в предел из отрывка.",
                "Оба значения укладываются в установленный отрывком предел.",
                "Оба значения выходят за установленный отрывком предел.")
    return None


def prepare(row, include_evidence):
    required = ("record_id","family","url","text_sha256","offsets","tier","rule")
    source = {key:row[key] for key in required}
    scope = source | {"document": row["document"], "quote": row["quote"]}
    prepared = {"s1": [source | {"text": row["quote"]}],
                "s2": [scope | {"question": row["question"], "answer": row["answer"]}], "s3": [], "s5": []}
    variant = scenarios(row)
    if variant is None:
        return prepared
    field, supported, contradicted, instruction, affirmative, negative = variant
    for (a, b), chosen, rejected in ((supported, affirmative, negative), (contradicted, negative, affirmative)):
        question = f"{field}. Вариант А — {a}. Вариант Б — {b}. {instruction}"
        prepared["s3"].append(scope | {"question": question, "chosen": chosen+"\n\n"+row["quote"],
                                       "rejected": rejected+"\n\n"+row["quote"]})
    if include_evidence:
        unknown = "не указано"
        flip = bool(sha256((row["record_id"]+"/evidence").encode()).digest()[0] % 2)
        partial = (unknown, supported[1]) if flip else (supported[0], unknown)
        contra = (contradicted[0], unknown) if flip else contradicted
        values = (supported, contra, partial, (unknown, unknown))
        arrangement = sorted(range(len(CLASSES)), key=lambda index:
                             sha256(f"evidence layout:{row['family']}:{index}".encode()).digest())
        for rotation in range(len(CLASSES)):
            states = [arrangement[(slot+rotation) % len(CLASSES)] for slot in range(len(CLASSES))]
            descriptions = []
            for name, state in zip(EVIDENCE_GROUPS, states, strict=True):
                a, b = values[state]
                descriptions.append(f"Группа {name}, вариант А — {a}, вариант Б — {b}.")
            question = " ".join([field+".", *descriptions, "Оцени, подтверждают ли данные утверждение по выдержке."])
            for name, state in zip(EVIDENCE_GROUPS, states, strict=True):
                prepared["s5"].append(scope | {"question": question, "claim": f"Группа {name}. {affirmative}",
                                               "label": CLASSES[state]})
    return prepared


def run(args):
    input_hashes = json.loads(args.qualification.read_text())["partitions"]
    args.output.mkdir(parents=True,exist_ok=False)
    summary = {}
    seen, seen_source_text = set(), set()
    for part in ("train","dev","test"):
        path = args.dataset/f"{part}.jsonl"
        if sha256(path.read_bytes()).hexdigest()!=input_hashes[part]["sha256"]:
            raise ValueError(f"{part} does not match the reviewed manifest")
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        families={row["family"] for row in rows}
        if len(families)!=len(rows) or not families.isdisjoint(seen):
            raise ValueError("A source family repeats within or between splits")
        seen.update(families)
        eligible = [row for row in rows if scenarios(row) is not None]
        evidence_rows = sorted(eligible,key=lambda row:sha256(("evidence:"+row["family"]).encode()).digest())
        if part == "train":
            evidence_rows = evidence_rows[:EVIDENCE_TRAIN_FAMILIES]
        evidence_families = {row["family"] for row in evidence_rows}
        data = defaultdict(list)
        for row in rows:
            transformed = prepare(row, row["family"] in evidence_families)
            canonical_text = " ".join(row["quote"].split()).casefold()
            if canonical_text in seen_source_text:
                transformed["s1"].clear()
            seen_source_text.add(canonical_text)
            for name, examples in transformed.items():
                data[name].extend(examples)
        summary[part]={"families":len(families)}
        for name in ("s1","s2","s3","s5"):
            path=args.output/f"{part}-{name}.jsonl"
            write_jsonl(path,data[name])
            summary[part][name]={"records":len(data[name]),"families":len({r['family'] for r in data[name]}),
                                 "sha256":sha256(path.read_bytes()).hexdigest()}
        summary[part]["s5"]["label_counts"] = Counter(row["label"] for row in data["s5"])
    summary["s4"]="pending qualified distillation source"
    summary["status"]="source-scoped, matched counterfactual inputs only; no training was started"
    args.report.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for item in ("dataset","qualification","output","report"):
        cli.add_argument(item,type=Path)
    run(cli.parse_args())
