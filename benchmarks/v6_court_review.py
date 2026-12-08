"""Freeze independently reviewed cases and their source-bound legal grading criteria."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def run(args):
    raw=args.candidates.read_bytes()
    candidate=json.loads(raw)
    sources={row["prefix"]:row for row in candidate["cases"]}
    reviews={}
    manifests={}
    for path in args.reviews:
        payload=path.read_bytes()
        manifests[path.name]=sha256(payload).hexdigest()
        for key,row in json.loads(payload).items():
            if key not in sources or key in reviews:
                raise ValueError(f"Unknown or multiply qualified court case {key}")
            reviews[key]=row
    held=[]
    for case in candidate["cases"]:
        if "review_state" not in case:
            held.append(case)
            continue
        verify=reviews.get(case["prefix"])
        if not verify or not verify["usable"] or not verify["quote_ok"]:
            continue
        if not verify["criteria"] or not verify["critical"] or case["quote"] not in case["document"]:
            raise ValueError(f"Missing independently qualified criteria for {case['prefix']}")
        if sha256(case["document"].encode()).hexdigest()!=case["source_sha256"]:
            raise ValueError("The complete legal source no longer matches the reviewed archive")
        reviewer=verify.get("reviewer","independent model")
        held.append(case|{"criteria":verify["criteria"],"critical":verify["critical"],
                          "review_state":f"{reviewer} against the complete court source"})
    if len({case["case_group"] for case in held})!=len(held):
        raise ValueError("A qualified docket appears more than once")
    if args.target is not None:
        if len(held)<args.target:
            raise ValueError(f"{len(held)} cases qualified, need {args.target}")
        held=held[:args.target]
    args.output.write_text(json.dumps(candidate|{"cases":held},ensure_ascii=False,indent=2)+"\n")
    result={"held_cases":len(held),"new_independently_reviewed":sum(
                case.get("review_state","").startswith("independent model") for case in held),
            "new_primary_model_reviewed":sum(case.get("review_state","").startswith("primary model") for case in held),
            "rejected_or_quote_not_qualified":[key for key,v in reviews.items() if not (v["usable"] and v["quote_ok"])],
            "source_sha256":sha256(raw).hexdigest(),"review_artifacts":manifests,
            "frozen_holdout_sha256":sha256(args.output.read_bytes()).hexdigest(),
            "outcomes":Counter(case.get("outcome_proposal","prior_prepared") for case in held),
            "human_expert_reviews":0}
    args.report.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("candidates","output","report"):
        cli.add_argument(key,type=Path)
    cli.add_argument("reviews",nargs="+",type=Path)
    cli.add_argument("--target",type=int,choices=(30,100))
    run(cli.parse_args())
