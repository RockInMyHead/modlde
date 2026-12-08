"""Summarize frozen held predictions by independent source family."""
import argparse
import json
from pathlib import Path

from benchmarks.v6_training_report import paired


def compact(path, key):
    report=json.loads(path.read_text())
    arms=report["arms"]
    if set(arms)!={"base","recurrent","additive","lora"}:
        raise ValueError(f"{path} lacks the complete prespecified comparison")
    metrics={name:{"epoch":row["selected_epoch"],"sha256":row["weights_sha256"],
                   "families_correct":row[key]["families_both_correct"],"families":row[key]["families"],
                   "by_rule":row[key]["by_rule"]} for name,row in arms.items()}
    for arm,row in arms.items():
        if target:=row["full_s2"]:
            metrics[arm]|={"target_nll":target["nll"],"exact_teacher_forced_quotes":target["exact_teacher_forced_quotes"],
                           "teacher_forced_quotes_by_overlap":target["teacher_forced_quotes_by_overlap"]}
    return {"selection_sha256":report["selection_sha256"],"base":report["base_fingerprint"],"metrics":metrics,
            "recurrent_vs":{name:paired(arms["recurrent"][key],row[key]) for name,row in arms.items() if name!="recurrent"}}


def run(args):
    native=compact(args.d1,"paired")
    swap=compact(args.swap,"source_swap")
    if any(native[key]!=swap[key] for key in ("base","selection_sha256")):
        raise ValueError("Held results were generated using different model selections")
    args.output.write_text(json.dumps({"scope":"first discriminating token and teacher-forced citation; separate from open generation",
                                       "d1":native,"source_swap":swap},indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("d1","swap","output"):
        cli.add_argument(key,type=Path)
    run(cli.parse_args())
