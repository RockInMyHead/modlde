"""Audit evaluation-only snapshots and prepare a review queue for judicial analysis."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

DOCKET=re.compile(r"\b(?:[АA]\d{2}[-–]\d{1,8}/\d{2,4}|\d+[а-яa-z]{0,3}[-–]\d{1,8}/\d{2,4}|(?:ГКПИ|АКПИ|КАС|АПЛ)[ -]?\d{2,4}[-–]\d+|\d{1,4}[-–][А-ЯЁ]{2,6}\d{2}[-–]\d+)\b",re.I)
WHITESPACE=re.compile(r"\s+")


def normalize(text):
    return WHITESPACE.sub(" ",text.strip().lower().replace("ё","е").replace("–","-"))


def family(source):
    if match:=DOCKET.search(source[:800]):
        return normalize(match[0]).replace("а","a")
    return "sha256:"+sha256(normalize(source).encode()).hexdigest()


def read_array(path):
    decoder=json.JSONDecoder()
    with path.open() as stream:
        buffer=stream.read(1)
        if buffer!="[":
            raise ValueError("Expected a JSON array")
        buffer=""
        while True:
            buffer=buffer.lstrip().lstrip(",").lstrip()
            if not buffer:
                buffer=stream.read(65536)
                if not buffer:
                    raise ValueError("Broken array")
                continue
            if buffer.startswith("]"):
                return
            try:
                row,end=decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                more=stream.read(65536)
                if not more or len(buffer)>2*1024**2:
                    raise
                buffer+=more
                continue
            yield row
            buffer=buffer[end:]


def external_benchmarks(source,old_courts,output):
    prior=set()
    for path in old_courts.glob("*.txt"):
        prior.update(normalize(found).replace("а","a") for found in DOCKET.findall(path.read_text()[:1000]))
    seen=defaultdict(list)
    meta=Counter()
    for row in read_array(source/"sud-resh.json"):
        meta["raw_rows"]+=1
        court=row["source"]
        key=family(court)
        if key in prior:
            meta["prior_court_rows_excluded"]+=1
            continue
        answer=normalize(row["correct_answer"])
        support=bool(len(answer)>=32 and answer in normalize(court))
        seen[key].append({"id":row["id"],"case_group":key,"category":row["category"],"question":row["instruction"],
                          "context":row["text"],"answer_from_publisher":row["correct_answer"],"original_act_sha256":sha256(court.encode()).hexdigest(),
                          "reference_in_act_after_normalization":support,"review_state":"requires_independent_review"})
        meta["verbatim_supported_rows"]+=int(support)
    rng=random.Random(231219)
    keys=sorted(seen)
    rng.shuffle(keys)
    # Reserve distinct docket families for open questions and multi-step questions.
    open_tasks=[]
    multistep=[]
    held=set()
    def candidates(key):
        return sorted(seen[key],key=lambda row:(not row["reference_in_act_after_normalization"],row["id"]))

    anchor_counts={key:len({r["question"] for r in seen[key] if r["reference_in_act_after_normalization"]})
                   for key in keys}
    ranked=sorted(keys,key=anchor_counts.get,reverse=True)
    reserved_multi=set([key for key in ranked if anchor_counts[key]>=2][:40])
    anchored_open=set([key for key in ranked if anchor_counts[key] and key not in reserved_multi][:100])
    for key in ranked:
        if key in anchored_open:
            continue
        choices=candidates(key)
        unique={}
        for row in choices:
            unique.setdefault(row["question"],row)
        if len(multistep)<200 and len(unique)>=2:
            steps=list(unique.values())[:2]
            multistep.append({"case_group":key,"steps":steps,"review_state":"requires_independent_review"})
            held.add(key)
    sort_key=lambda key:not any(r["reference_in_act_after_normalization"] for r in seen[key])
    keys.sort(key=sort_key)
    for key in keys:
        if key not in held and len(open_tasks)<500:
            open_tasks.append(candidates(key)[0])
    published=[]
    canary=0
    for line in (source/"legalbench-ru.jsonl").read_text().splitlines():
        row=json.loads(line)
        if "_canary" in row:
            canary+=1
            continue
        published.append(row)
    shortlisted={}
    for filename,rows in (("court-open-review.jsonl",open_tasks),("court-multistep-review.jsonl",multistep)):
        path=source/filename
        with path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row,ensure_ascii=False)+"\n")
        shortlisted[filename]={"rows":len(rows),"sha256":sha256(path.read_bytes()).hexdigest()}
    summary={"sources":json.loads((source/"source-manifest.json").read_text()),"court":dict(meta) | {
        "distinct_case_groups":len(seen),"groups_with_docket":sum(not key.startswith("sha256:") for key in seen),
        "open_review_candidates":len(open_tasks),
        "open_candidates_with_literal_anchor":sum(r["reference_in_act_after_normalization"] for r in open_tasks),
        "multi_step_review_candidates":len(multistep),
        "multi_step_with_two_literal_anchors":sum(all(r["reference_in_act_after_normalization"] for r in task["steps"])
                                                   for task in multistep)},
        "legalbench_ru":{"rows":len(published),"canaries_excluded":canary,
                         "publisher_holdout":sum(r.get("split")=="holdout" for r in published),
                         "needs_expert_review":sum(r.get("needs_expert_review") is True for r in published),
                         "rows_with_temporal_source":sum(bool(r.get("temporal_text")) for r in published),
                         "by_answer_type":dict(Counter(r.get("answer_type") for r in published))},
        "outputs":shortlisted,
        "used_in_training":False,"passed_independent_expert_review":False}
    output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("court","legalbench_ru")},ensure_ascii=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("source","old_courts","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    external_benchmarks(args.source,args.old_courts,args.output)
