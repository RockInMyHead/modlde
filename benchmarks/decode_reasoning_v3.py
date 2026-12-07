"""Use the internal block during both native prefill and iterative 27B decoding."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_unflatten

from model.reasoning_v3 import LegalReasoningBlock
from model.stream27 import load_tokenizer, log, new_cache, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json
from model.train27 import attach, prompt_tokens, snapshot
from model.train_reasoning_v3 import LORA, load_split


def build_prompt(tokenizer, row, short):
    if short:
        original = row["question"].split(". ", 1)[0]
        question = original + ". Укажи только, действовало ли указанное положение на эту дату. Ответь коротко."
        row = row | {"question": question}
    return prompt_tokens(tokenizer, row)


def run(args):
    started = monotonic()
    guard = HostBudget(args.output.parent)
    checkpoint = open_checkpoint(args.model)
    experiment = json.loads((args.adapter / "training.json").read_text())
    settings = experiment["identity"]
    if settings["model"] != checkpoint.fingerprint:
        raise ValueError("Adapter is bound to another base 27B checkpoint")
    loaded = {}
    for arm in ("reasoning", "lora"):
        path = args.adapter / arm / "weights.safetensors"
        if sha256(path.read_bytes()).hexdigest() != experiment[arm]["sha256"]:
            raise ValueError(f"{arm} weights differ from selected checkpoint")
        loaded[arm] = mx.load(str(path))
    reasoning = LegalReasoningBlock(checkpoint.args.hidden_size, settings["width"], settings["iterations"])
    reasoning.update(tree_unflatten(loaded["reasoning"]))
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    test = sorted((row for row in load_split(args.data, "test") if row["category"] == args.category),
                  key=lambda row: row["id"])
    row = test[0]
    prompt = build_prompt(tokenizer, row, args.short)
    norm, head = checkpoint.norm_and_head()
    arms = [{"arm": arm, "cache": [new_cache(i) for i in range(64)], "tokens": [], "finished": False,
             "first_token_seconds": None} for arm in ("base", "reasoning", "lora")]
    for position in range(args.max_tokens):
        active = [arm for arm in arms if not arm["finished"]]
        if not active:
            break
        states = [checkpoint.embedding([arm["tokens"][-1]] if position else prompt) for arm in active]
        for index in range(64):
            block = checkpoint.block(index)
            if index == 63:
                attach(block, LORA)
                unmodified = tree_unflatten(snapshot(block))
                lora = tree_unflatten(loaded["lora"])
            next_states = []
            for arm, previous in zip(active, states, strict=True):
                if index == 63:
                    block.update(lora if arm["arm"] == "lora" else unmodified)
                    if arm["arm"] == "reasoning":
                        previous = reasoning(previous)
                cache = arm["cache"][index]
                result = step(block, previous, cache)
                mx.eval(result, cache.state)
                next_states.append(result)
            states = next_states
            del block, next_states
            mx.clear_cache()
            if index % 8 == 0 or index == 63:
                guard.check(f"decode_layer_{index}", health=index == 63)
        for arm, hidden in zip(active, states, strict=True):
            token = mx.argmax(head(norm(hidden[:, -1]))[0]).item()
            if position == 0:
                arm["first_token_seconds"] = round(monotonic() - started, 3)
            arm["finished"] = token in tokenizer.eos_token_ids
            if not arm["finished"]:
                arm["tokens"].append(token)
        log(phase="decode", step=position + 1, seconds=round(monotonic() - started, 2),
            arms=[{"arm": arm["arm"], "text": tokenizer.decode(arm["tokens"]), "done": arm["finished"]} for arm in arms])
    tested = []
    for arm in arms:
        text = tokenizer.decode(arm["tokens"])
        tested.append({
            "arm": arm["arm"], "answer": text, "token_ids": arm["tokens"], "exact_quote": row["quote"] in text,
            "first_token_seconds": arm["first_token_seconds"], "finish": "eos" if arm["finished"] else "length",
        })
    output = {"category": args.category, "document_id": row["id"], "source": row["url"],
              "prompt_shortened": args.short, "max_tokens": args.max_tokens, "reference": row["reference"],
              "seconds": round(monotonic() - started, 3), "memory": guard.check("free_decode_finished", health=True),
              "responses": tested}
    atomic_json(args.output, output)
    log(phase="complete", **output)
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "adapter", "data", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--category", default="commencement")
    cli.add_argument("--max-tokens", type=int, default=24)
    cli.add_argument("--short", action="store_true")
    run(cli.parse_args())
