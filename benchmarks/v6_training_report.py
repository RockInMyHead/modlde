"""Summarize actual epoch receipts with family-level paired comparisons."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path


def correct(scores):
    return {family: all(position["margin"]>0 for position in pair)
            for family,pair in scores["margins"].items()}


def paired(left,right):
    a,b=correct(left),correct(right)
    if set(a)!=set(b):
        raise ValueError("An epoch comparison has mismatched source families")
    wins=sum(a[key] and not b[key] for key in a)
    losses=sum(b[key] and not a[key] for key in a)
    different=wins+losses
    probability=min(1.,2*sum(comb(different,k) for k in range(min(wins,losses)+1))/2**different)
    return {"wins":wins,"losses":losses,"ties":len(a)-different,"exact_two_sided_sign_p":probability}


def shorten(row):
    m=row["dev"]
    return {"step":row["step"],"trained_target_tokens":row["trained_target_tokens"],"parameters":row["parameters"],
            "changed_parameters":row["changed_parameters"],"weights_sha256":row["weights_sha256"],
            "dev_families_exact":m["paired"]["families_both_correct"],"dev_families_total":m["paired"]["families"],
            "dev_by_rule":m["paired"]["by_rule"],"dev_target_nll":m["s2"]["nll"],
            "teacher_forced_exact_quotes":m["s2"]["exact_teacher_forced_quotes"],
            "replay_nll":m["replay"]["nll"],"replay_argmax":m["replay"]["argmax_correct"],
            "replay_positions":m["replay"]["tokens"],"peak_mlx_mib":m["memory"]["mlx_peak_mib"]}


def run(args):
    arms={}
    for arm in ("recurrent","lora","additive"):
        states={}
        for path in sorted((args.adapter/arm).glob("epoch-*.json")):
            row=json.loads(path.read_text())
            if sha256(path.with_suffix(".safetensors").read_bytes()).hexdigest()!=row["weights_sha256"]:
                raise ValueError(f"Checkpoint changed: {path.name}")
            states[row["epoch"]]=row
        if states:
            arms[arm]=states
    base=next(states[0] for states in arms.values())
    baseline=base["dev"]["paired"]
    if any(correct(states[0]["dev"]["paired"])!=correct(baseline) for states in arms.values()):
        raise ValueError("The zero-initialized variants diverge before training")
    for epoch in (1,2,3):
        for states in arms.values():
            if epoch in states and states[epoch]["step"]!=125*epoch:
                raise ValueError("Unexpected optimizer count at a frozen epoch")
    by_epoch={}
    for epoch in (1,2,3):
        available={arm:states[epoch] for arm,states in arms.items() if epoch in states}
        if not available:
            continue
        a8=available.get("recurrent")
        by_epoch[epoch]={"metrics":{arm:shorten(row) for arm,row in available.items()},
                        "versus_base":{arm:paired(row["dev"]["paired"],baseline) for arm,row in available.items()},
                        "recurrent_vs_controls":{arm:paired(a8["dev"]["paired"],row["dev"]["paired"]) for arm,row in available.items()
                                                 if a8 and arm!="recurrent"}}
    summary={"scope":"paired source families on selection dev; do not treat as confirmation of open legal quality",
             "base":shorten(base),"epochs":by_epoch}
    args.report.write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("adapter",type=Path)
    cli.add_argument("report",type=Path)
    run(cli.parse_args())
