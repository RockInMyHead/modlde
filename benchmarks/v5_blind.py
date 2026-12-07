"""Blind legal scoring at multiple token budgets without duplicating identical answers."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from benchmarks.v5_open_cases import RUBRIC


def write(path,payload):
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")


def pack(args):
    raw_sources = args.holdout.read_bytes()
    digest = sha256(raw_sources).hexdigest()
    cases = {row["prefix"]:row for row in json.loads(raw_sources)["cases"]}
    alignment = None
    replies = {}
    for path in (args.generation, *args.compare):
        generation = json.loads(path.read_text())
        if generation.get("state") != "complete":
            raise ValueError("A blind qualification needs completed model trajectories")
        if generation["identity"]["holdout_sha256"] != digest:
            raise ValueError("The evaluator's sources differ from the generator's pinned input")
        comparison = (generation["max_tokens"], generation["verdict_first"],
                      {reply["case"] for reply in generation["responses"]})
        if alignment is not None and comparison != alignment:
            raise ValueError("Compare only matching cases, budgets and verdict instructions")
        alignment = comparison
        for reply in generation["responses"]:
            key = reply["case"], reply["arm"]
            if key in replies:
                raise ValueError("Each case and variant requires one response")
            replies[key] = reply
    by_case=defaultdict(list)
    for reply in replies.values():
        by_answer={}
        for limit, item in reply["slices"].items():
            text=item["text"]
            answer=by_answer.setdefault(text,{"budgets":[],"finish_by_budget":{},"exact_quote":item["exact_quote"]})
            answer["budgets"].append(int(limit))
            answer["finish_by_budget"][limit]=item["finish"]
        for text, description in by_answer.items():
            label={"arm":reply["arm"], "case":reply["case"],**description}
            by_case[reply["case"]].append((label,text))
    order=random.Random(193721)
    packet={}
    names={}
    for key, answers in sorted(by_case.items()):
        source=cases[key]
        group={field:source[field] for field in ("docket","question","criteria","document","quote")}
        if "critical" in source:
            group["critical"]=source["critical"]
        group["answers"]={}
        order.shuffle(answers)
        for label,text in answers:
            name=f"answer-{len(names)+1:03}"
            names[name]=label
            group["answers"][name]=text
        packet[key]=group
    write(args.packet,{"rubric":RUBRIC,"cases":packet,
                       "instructions":"Оцени только видимый ответ. Верни score 0–4, существенную ошибку critical true/false, точность цитаты exact_quote true/false и короткую причину."})
    write(args.key,names)


def score(args):
    key=json.loads(args.key.read_text())
    grades=json.loads(args.grades.read_text())
    if grades.keys()!=key.keys():
        raise ValueError("Each blinded answer needs one independent grade")
    arms=defaultdict(lambda:defaultdict(dict))
    for name,value in grades.items():
        if type(value["score"])!=int or not 0<=value["score"]<=4:
            raise ValueError(f"{name} has a score outside rubric")
        if type(value["critical"])!=bool or type(value["exact_quote"])!=bool or not value["reason"]:
            raise ValueError(f"{name} has an incomplete grade")
        label=key[name]
        for cap in label["budgets"]:
            arms[label["arm"]][cap][label["case"]]=value | {"finish":label["finish_by_budget"][str(cap)],
                                                               "canonical_quote_in_text":label["exact_quote"]}
    result={}
    for arm,records in arms.items():
        result[arm]={}
        for cap,scores in records.items():
            other=arms.get("base",{}).get(cap,{})
            pairs=[score["score"]-other[case]["score"] for case,score in scores.items() if case in other]
            n=len(scores)
            result[arm][cap]={"cases":scores,"mean":sum(s["score"] for s in scores.values())/n,
                              "exact_quotes":sum(s["exact_quote"] for s in scores.values()),
                              "critical":sum(s["critical"] for s in scores.values()),
                              "paired_delta_vs_base":pairs}
    write(args.output,result)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    sub=cli.add_subparsers(dest="action",required=True)
    pack_cli=sub.add_parser("pack")
    for arg in ("generation","holdout","packet","key"):
        pack_cli.add_argument(arg,type=Path)
    pack_cli.add_argument("--compare", type=Path, action="append", default=[])
    score_cli=sub.add_parser("score")
    for arg in ("key","grades","output"):
        score_cli.add_argument(arg,type=Path)
    args=cli.parse_args()
    (pack if args.action=="pack" else score)(args)
