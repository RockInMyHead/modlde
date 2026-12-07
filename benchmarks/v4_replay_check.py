"""Small independent common-skill retention check with greedy option scoring."""
import argparse
import json
from pathlib import Path
import random

import mlx.core as mx
from mlx.utils import tree_unflatten

from benchmarks.v4_decode import StageReader, load_arms
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json, staged_layers
from model.train27 import attach, snapshot
from model.training_v4 import LORA
from model.v4_prompts import render_prompt


QUESTIONS = (
    ("math", "После скидки 20% цена составила 960 рублей. Какой была цена до скидки?", "1200 рублей", "1152 рубля"),
    ("math", "В трёх пачках по 18 листов, 11 листов использовали. Сколько листов осталось?", "43 листа", "47 листов"),
    ("logic", "Все дубы в парке пронумерованы. Дерево без номера. Можно ли заключить, что оно дуб?", "Нет", "Да"),
    ("logic", "Ирина пришла раньше Анны. Павел пришёл после Анны. Кто из троих пришёл первым?", "Ирина", "Павел"),
    ("language", "Выбери грамматически правильный вариант со словом «договор».", "К обоим договорам приложили листы.", "К обоим договора приложили листы."),
    ("language", "Какое слово описывает время действия в предложении «Мы вернулись поздно»?", "поздно", "вернулись"),
)


def run(args):
    checkpoint = open_checkpoint(args.model)
    guard = HostBudget(args.output.parent)
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    arms, modules = load_arms(checkpoint, args.adapter, args.arms)
    mix = random.Random(55138)
    cases = []
    for group, question, right, wrong in QUESTIONS:
        options = [right, wrong]
        mix.shuffle(options)
        user = f"{question}\n1. {options[0]}\n2. {options[1]}\nОтветь одной цифрой."
        tokens = tokenizer.encode(render_prompt(tokenizer, {"document": "", "question": user}), add_special_tokens=False)
        cases.append({"group": group, "question": question, "options": options,
                      "answer": options.index(right) + 1, "tokens": tokens})
    digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in (1, 2)]
    if not all(len(ids) == 1 for ids in digits):
        raise ValueError("Both choices must be single tokens")
    choices = mx.array([ids[0] for ids in digits])
    reader = StageReader(checkpoint, args.adapter / "inference-cache", args.cache_mib)
    states = [checkpoint.embedding(case.pop("tokens")) for case in cases]
    with staged_layers(range(63), reader, prefetched=True) as staged:
        for index, raw in staged:
            native = raw.block(index)
            states = [step(native, state) for state in states]
            mx.eval(states)
            del native, raw
            mx.clear_cache()
            if index % 8 == 0:
                guard.check("v4_independent_replay", health=True)
    norm, head = checkpoint.norm_and_head()
    native = attach(reader(63).block(63), LORA)
    unchanged = tree_unflatten(snapshot(native))
    observations = []
    for name in args.arms:
        native.update(arms["lora"] if name == "lora" else unchanged)
        results = []
        for state, case in zip(states, cases, strict=True):
            current = modules[name](state) if name in modules and name != "cross" else state
            scores = head(norm(step(native, current)[:, -1]))[0]
            picked = 1 + mx.argmax(scores[choices]).item()
            free = scores.argmax().item()
            results.append(case | {"picked": picked, "correct": picked == case["answer"],
                                   "unrestricted_first_token": tokenizer.decode([free])})
        observations.append({"arm": name, "correct": sum(result["correct"] for result in results),
                             "total": len(results), "cases": results})
    atomic_json(args.output, {"arms": observations, "scope": "six manually written tasks, two-option scoring",
                              "memory": guard.check("v4_replay_complete", health=True), **reader.telemetry()})
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "adapter", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--arms", nargs="+", default=("base", "reasoning", "lora", "recurrent"))
    cli.add_argument("--cache-mib", type=int, default=8192)
    run(cli.parse_args())
