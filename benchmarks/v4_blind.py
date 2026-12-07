"""Blind an open generation run and score paired legal material errors."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random


SCORES = {"incorrect": 0, "partial": 1, "correct": 2}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def pack(args):
    generation = json.loads(args.generation.read_text())
    if not generation.get("memory"):
        raise ValueError("The generation run is incomplete")
    if generation["holdout_sha256"] != sha256(args.holdout.read_bytes()).hexdigest():
        raise ValueError("The generation run used a different holdout")
    cases = {case["prefix"]: case for case in json.loads(args.holdout.read_text())["cases"]}
    randomizer = random.Random(962431)
    responses = generation["responses"].copy()
    randomizer.shuffle(responses)
    mapping, packet = {}, {}
    for response_index, response in enumerate(responses, 1):
        case_id = response["case"]
        case = cases[case_id]
        public_id = f"answer-{response_index:03d}"
        mapping[public_id] = {"case": case_id, "arm": response["arm"],
                              "cap": generation["max_tokens"], "finish": response["finish"]}
        public = packet.setdefault(case_id, {key: case[key] for key in ("question", "criteria", "document", "quote")})
        public.setdefault("answers", {})[public_id] = response["answer"]
    write(args.packet, {"instructions": "Оцени каждое фактическое утверждение по документу. "
           "Используй correct, partial или incorrect для юридического содержания. "
           "Существенно противоположный вывод, выдуманное правило или источник оцени как incorrect. "
           "Оцени дословность отдельно. exact_quote — true для дословной цитаты, относящейся к вопросу. "
           "false при изменении цитаты либо её отсутствии. Для каждого ответа укажи короткую причину.",
           "cases": packet})
    write(args.key, mapping)


def score(args):
    key = json.loads(args.key.read_text())
    assessment = json.loads(args.assessment.read_text())
    if key.keys() != assessment.keys():
        raise ValueError("Expected one blinded grade for every response")
    arms = defaultdict(dict)
    for answer, judgment in assessment.items():
        state = key[answer]
        verdict = judgment["legal"]
        if verdict not in SCORES or type(judgment["exact_quote"]) is not bool or not judgment["reason"]:
            raise ValueError("Malformed grade")
        arms[state["arm"]][state["case"]] = state | judgment
    baseline = arms["base"]
    metric = {}
    for arm, cases in arms.items():
        paired = [SCORES[case["legal"]] - SCORES[baseline[doc]["legal"]] for doc, case in cases.items()]
        wins, losses = sum(delta > 0 for delta in paired), sum(delta < 0 for delta in paired)
        trials = wins + losses
        p = min(1., 2 * sum(comb(trials, k) for k in range(min(wins, losses) + 1)) / 2**trials)
        metric[arm] = {"correct": sum(c["legal"] == "correct" for c in cases.values()),
                       "partial": sum(c["legal"] == "partial" for c in cases.values()),
                       "incorrect": sum(c["legal"] == "incorrect" for c in cases.values()),
                       "exact_quotes": sum(c["exact_quote"] for c in cases.values()),
                       "wins_vs_base": wins, "ties_vs_base": len(paired) - trials, "losses_vs_base": losses,
                       "paired_sign_p_two_sided": p, "cases": cases}
    write(args.output, metric)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="action", required=True)
    pack_cli = sub.add_parser("pack")
    for item in ("generation", "holdout", "packet", "key"):
        pack_cli.add_argument(item, type=Path)
    score_cli = sub.add_parser("score")
    for item in ("key", "assessment", "output"):
        score_cli.add_argument(item, type=Path)
    args = cli.parse_args()
    (pack if args.action == "pack" else score)(args)
