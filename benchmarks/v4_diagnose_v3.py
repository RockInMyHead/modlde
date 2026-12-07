"""Replay the archived V3 date failure and compare native cache paths."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_unflatten

from benchmarks.decode_reasoning_v3 import build_prompt
from benchmarks.v4_decode import StageReader
from model.reasoning_v3 import LegalReasoningBlock
from model.stream27 import load_tokenizer, log, new_cache, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json, staged_layers
from model.train_reasoning_v3 import load_split


def rms(values):
    return mx.sqrt(mx.mean(values.astype(mx.float32)**2, axis=-1))


def diagnostics(scores, eos, recorded):
    scores = scores.astype(mx.float32)
    probabilities = mx.softmax(scores)
    leader = int(mx.argmax(scores).item())
    runner_up_value = mx.topk(scores, 2).min()
    return {"argmax": leader, "p_eos": probabilities[eos].sum().item(),
            "recorded_logit": scores[recorded].item(),
            "entropy_nats": -(probabilities * (scores - mx.logsumexp(scores))).sum().item(),
            "leader_margin": (scores[leader] - runner_up_value).item()}


def run(args):
    started = monotonic()
    checkpoint = open_checkpoint(args.model)
    guard = HostBudget(args.output.parent)
    saved = json.loads(args.trajectory.read_text())
    row, = [r for r in load_split(args.data, "test") if r["id"] == saved["document_id"]]
    history, = [r["token_ids"] for r in saved["responses"] if r["arm"] == "reasoning"]
    tok = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    prompt = build_prompt(tok, row, saved["prompt_shortened"])
    experiment = json.loads((args.adapter / "training.json").read_text())
    settings = experiment["identity"]
    path = args.adapter / "reasoning/weights.safetensors"
    if settings["model"] != checkpoint.fingerprint or sha256(path.read_bytes()).hexdigest() != experiment["reasoning"]["sha256"]:
        raise ValueError("Archived trajectory does not match the V3 model and adapter")
    reason = LegalReasoningBlock(checkpoint.args.hidden_size, settings["width"], settings["iterations"])
    reason.update(tree_unflatten(mx.load(str(path))))
    norm, head = checkpoint.norm_and_head()
    entire = checkpoint.embedding([*prompt, *history[:-1]])
    incremental = [entire[:, :len(prompt)], *(entire[:, i:i+1]
                   for i in range(len(prompt), entire.shape[1]))]
    reader = StageReader(checkpoint, args.cache, args.cache_mib)
    with staged_layers(range(63), reader, prefetched=True) as staged:
        for index, raw in staged:
            layer = raw.block(index)
            entire = step(layer, entire)
            cache = new_cache(index)
            outputs = []
            for h in incremental:
                value = step(layer, h, cache)
                mx.eval(value, cache.state)
                outputs.append(value)
            mx.eval(entire)
            incremental = outputs
            if index % 8 == 0:
                log(phase="v3_cache_replay", index=index,
                    last_hidden_max_abs=mx.abs(entire[:, -1:] - incremental[-1]).max().item(),
                    memory=guard.check("v3_cache_replay", health=True))
            del raw, layer, cache
            mx.clear_cache()
    final = reader(63).block(63)
    result = []
    baseline = step(final, entire)
    mx.eval(baseline)
    modified = reason(entire)
    no_cache = step(final, modified)
    mx.eval(no_cache)
    cache = new_cache(63)
    eos = mx.array(sorted(tok.eos_token_ids))
    for pos, (token, h) in enumerate(zip(history, incremental, strict=True)):
        cached_full = step(final, reason(h), cache)
        mx.eval(cached_full, cache.state)
        index = len(prompt) - 1 + pos
        before = entire[:, index]
        ref = head(norm(no_cache[:, index]))[0]
        cached = head(norm(cached_full[:, -1]))[0]
        base = head(norm(baseline[:, index]))[0]
        item = {"step": pos + 1, "recorded": token, "recorded_text": tok.decode([token]),
                "cached": diagnostics(cached, eos, token), "full": diagnostics(ref, eos, token),
                "base_full": diagnostics(base, eos, token), "native_hidden_rms_before_adapter": rms(before).item(),
                "adapter_delta_rms": rms(modified[:, index].astype(mx.float32) - before.astype(mx.float32)).item(),
                "cache_hidden_delta_rms": rms((cached_full[:, -1].astype(mx.float32) -
                                              no_cache[:, index].astype(mx.float32))).item(),
                "cache_logit_max_abs": mx.abs(cached.astype(mx.float32) - ref.astype(mx.float32)).max().item()}
        result.append(item)
    report = {"case": row["id"], "seconds": monotonic() - started, "base_fingerprint": checkpoint.fingerprint,
              "native_cache_types": {"delta": 48, "kv": 16}, "measurements": result,
              "memory": guard.check("v3_cache_replay_complete", health=True), **reader.telemetry()}
    atomic_json(args.output, report)
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "adapter", "data", "trajectory", "cache", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--cache-mib", type=int, default=6144)
    run(cli.parse_args())
