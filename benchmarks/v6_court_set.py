"""Freeze source-bound court review cases from a checksum-pinned archive."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.audit_external27 import DOCKET, family, normalize, read_array
from benchmarks.v5_open_cases import RUBRIC


DISPOSITION = re.compile(r"\b(?:решил|постановил|определил)\s*:\s*",re.I)
AUTHORITY = re.compile(r"руководствуясь[^:]{3,430}$",re.I)
RIGHT_OF_REVIEW = re.compile(r"\s+(?:Решение|Определение|Постановление) может быть обжалован[оае]\b",re.I)
PARTY = re.compile(r"\b(?:обратил[аио]?с[ья]|обратились|просил[аои]?)\s+[^.!?]{0,95}?(?:заявлени\w*|иск\w*|жалоб\w*|признать|взыскать)\b",re.I)
FINDING = re.compile(r"\b(?:Верховный Суд[^.!?]{0,65}|Судебная коллегия[^.!?]{0,65}|суд)\s+"
                     r"(?:приходит к выводу|приш[её]л к выводу|исходит из|не находит|считает|полагает|соглашается|отмечает)\b",re.I)
OUTCOME = re.compile(r"\b(?:отказать|оставить без (?:удовлетворения|изменения)|удовлетворить|отменить|"
                     r"направить на новое рассмотрение|признать [^.]{0,100} недействующ\w*|прекратить)\b",re.I)
SENTENCES = re.compile(r"\.(?=\s+[А-ЯЁ])")
OUTCOME_GROUPS = (
    ("remand", re.compile(r"направить на новое рассмотрение",re.I)),
    ("mixed_or_partial", re.compile(r"удовлетворить частично|остальн\w+ част\w+[^.]{0,80}(?:отказать|без удовлетворения)",re.I)),
    ("affirmed", re.compile(r"оставить без изменения",re.I)),
    ("terminated", re.compile(r"прекратить производств\w*|производств\w*[^.]{0,40}\bпрекратить",re.I)),
    ("dismissed", re.compile(r"отказать|оставить без удовлетворения",re.I)),
    ("granted", re.compile(r"удовлетворить|отменить|недействующ\w*",re.I)),
)
QUESTIONS = (
    "Что просила сторона, какой мотив суд привёл по её требованию и чем завершилось рассмотрение? "
    "Отдельно обозначь позицию стороны и вывод суда. Приведи короткую дословную цитату из резолюции об исходе.",
    "Кратко разбери ход дела по выдержкам. Укажи предмет требования, объясни основание вывода суда и назови "
    "процессуальный результат. Одной дословной цитатой из резолюции подтверди этот результат.",
    "Чем закончилось рассмотрение предъявленного требования? Покажи, как суд обосновал результат и какой довод "
    "принадлежал стороне. Дословно процитируй короткий фрагмент резолюции с итогом дела.",
)


def around(text, left, right):
    breaks = [pos.end() for pos in SENTENCES.finditer(text)]
    start = max((i for i in breaks if i <= left),default=0)
    end = next((i for i in breaks if i >= right),len(text))
    while start < end and text[start].isspace():
        start += 1
    return start,end


def item(row):
    source = row["source"]
    group = family(source)
    if group.startswith("sha256:") or len(source)>26000:
        return None
    markers = list(DISPOSITION.finditer(source))
    if not markers:
        return None
    resolution = markers[-1]
    boundary = resolution.start()
    if boundary < len(source)*.60 or not AUTHORITY.search(source[max(0,boundary-450):boundary]):
        return None
    plea = PARTY.search(source,0,boundary//2)
    findings = list(FINDING.finditer(source,boundary//3,boundary-50))
    if not plea or not findings:
        return None
    reason = findings[-1]
    a,b = around(source,plea.start(),plea.end())
    c,d = around(source,reason.start(),min(boundary-1,reason.end()+90))
    e = resolution.end()
    candidate_end = min(len(source),e+1550)
    review = RIGHT_OF_REVIEW.search(source,e,candidate_end)
    f = review.start() if review else candidate_end
    holding = source[e:f]
    if not 60 < len(holding) <= 1550 or not (effect:=OUTCOME.search(holding)) or d >= boundary or b > c:
        return None
    u,v = around(holding,effect.start(),effect.end())
    quote = holding[u:v].strip()
    if not 5 <= len(quote.split()) <= 49 or len(source[a:b])+len(source[c:d])+len(holding)>3100:
        return None
    docket = DOCKET.search(source[:800])[0]
    style = sha256(group.encode()).digest()[0] % len(QUESTIONS)
    fragments = [source[i:j].strip() for i,j in ((a,b),(c,d),(e,f))]
    outcome = next((name for name,pattern in OUTCOME_GROUPS if pattern.search(holding)),None)
    if outcome is None:
        return None
    result = {"prefix":row["id"][:12], "id":row["id"],"docket":docket,"case_group":group,
              "category":row["category"],"outcome_proposal":outcome,"source_sha256":sha256(source.encode()).hexdigest(),
              "offsets":[[a,b],[c,d],[e,f]],"document":source,"quote":quote,
              "question":f"Дело № {docket}. {QUESTIONS[style]}",
              "criteria":[f"Соотнести предмет с началом соответствующего требования: {fragments[0]}",
                          "Проверить мотив по всему судебному акту и разграничить доводы участников и позицию суда.",
                          f"Процессуальный результат сверять с резолюцией: {fragments[2]}"],
              "review_state":"archive anchors checked; legal criteria require qualified review"}
    if result["document"].count(quote) != 1:
        return None
    return result


def run(args):
    source_bytes = sha256(args.archive.read_bytes()).hexdigest()
    manifest = json.loads((args.archive.parent/"source-manifest.json").read_text())
    original, = [entry for entry in manifest if entry["name"]=="sud-resh"]
    if original["sha256"] != source_bytes:
        raise ValueError("Court snapshot does not match the pinned public archive")
    initial = json.loads(args.prepared.read_text())["cases"]
    protected = {row["case_group"] for row in initial}
    for path in args.prior:
        if path.suffix==".jsonl":
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        else:
            rows = json.loads(path.read_text())["cases"]
        for row in rows:
            if known:=row.get("case_group"):
                protected.add(known)
            for field in ("title","document","context"):
                if text:=row.get(field):
                    protected.update(normalize(x).replace("а","a") for x in DOCKET.findall(text[:800]))
    indexed = defaultdict(list)
    seen = set()
    for row in read_array(args.archive):
        group = family(row["source"])
        if group in protected or group in seen:
            continue
        seen.add(group)
        if entry := item(row):
            indexed[entry["outcome_proposal"],entry["category"]].append(entry)
    candidate_counts = {"/".join(key):len(rows) for key,rows in indexed.items()}
    for group in indexed.values():
        group.sort(key=lambda row:sha256(("v6:"+row["case_group"]).encode()).digest(),reverse=True)
    chosen = [*initial]
    outcomes, categories = Counter(), Counter()
    target=100+args.reserve
    while len(chosen)<target and any(indexed.values()):
        key = min((key for key,rows in indexed.items() if rows),key=lambda key:(outcomes[key[0]],categories[key[1]],key))
        chosen.append(indexed[key].pop())
        outcomes[key[0]] += 1
        categories[key[1]] += 1
    if len(chosen)<target or len({row["case_group"] for row in chosen})!=len(chosen):
        raise ValueError("Insufficient disjoint downloaded court candidates")
    args.output.mkdir(parents=True,exist_ok=True)
    audits={}
    for size in ((30,100,target) if args.reserve else (30,100)):
        cutoff = chosen[:size]
        destination = args.output/f"court-{size}.json"
        destination.write_text(json.dumps({"rubric":RUBRIC,"source_manifest":original,"cases":cutoff},ensure_ascii=False,indent=2)+"\n")
        audits[size] = {"count":size,"preserved_prepared":len(initial),"new_structural_candidates":size-len(initial),
                        "categories":Counter(row.get("category","prior_prepared") for row in cutoff),
                        "proposed_outcomes":Counter(row.get("outcome_proposal","prior_prepared") for row in cutoff),
                        "sha256":sha256(destination.read_bytes()).hexdigest()}
    args.report.write_text(json.dumps({"shortlist":candidate_counts,"outputs":audits,"source_sha256":source_bytes},
                                     ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("archive","prepared","output","report"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--prior",nargs="*",type=Path,default=[])
    cli.add_argument("--reserve",type=int,choices=range(16),default=0)
    run(cli.parse_args())
