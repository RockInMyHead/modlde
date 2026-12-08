"""Attested greedy continuation and exact draft-assisted streamed inference."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import select
import sys
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_map, tree_unflatten

from benchmarks.generation_metrics import answer_slices, repeated
from benchmarks.v4_decode import StageReader, load_arms
from model.cross_attention_v4 import LegalSourceAttention
from benchmarks.v5_draft import remember, rewind
from benchmarks.v5_trial_store import TrialStore
from model.stream27 import load_tokenizer, log, new_cache, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json, staged_layers
from model.train27 import attach, snapshot
from model.training_v4 import LORA, hashed, source_span
from model.v4_prompts import prompt_tokens, verdict_first_case


class Draft:
    def __init__(self, path, tokenizer):
        self.process = subprocess.Popen([sys.executable, "-Bu", "-m", "benchmarks.v5_draft",
                                         str(path), str(tokenizer)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True)
        try:
            self.sha256 = self.read(60)["sha256"]
        except BaseException:
            self.process.terminate()
            self.process.wait(timeout=10)
            raise
        self.peak_mib = 0.

    def read(self, timeout):
        ready, _, _ = select.select([self.process.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError("Draft worker did not answer in time")
        line = self.process.stdout.readline()
        if not line:
            raise OSError("Draft worker stopped before answering")
        return json.loads(line)

    def send(self, key, action, **data):
        self.process.stdin.write(json.dumps({"key": key, "action": action, **data}) + "\n")
        self.process.stdin.flush()
        received = self.read(30)
        self.peak_mib = received["peak_mib"]
        return received["proposals"]

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=30)


@dataclass
class Reply:
    case: dict
    arm: str
    prompt: list
    span: tuple | None
    depth: int
    diagnostics: bool = False
    tag: str = ""
    tokens: list = field(default_factory=list)
    eos_probability: list = field(default_factory=list)
    finish: str = "running"
    first_seconds: float | None = None

    def __post_init__(self):
        self.caches = [new_cache(i) for i in range(self.depth)]
        self.source = None
        self.key = f"{self.case['prefix']}:{self.arm}"
        self.resume_length = 0
        self.traces = []
        self.last_layer_stats = []

    def add(self, token, probability, eos):
        self.eos_probability.append(probability)
        if token in eos:
            self.finish = "eos"
        else:
            self.tokens.append(token)
            if repeated(self.tokens):
                self.finish = "repetition"
        if self.finish != "running":
            self.caches.clear()
            self.source = None

    def results(self, tokenizer, limits):
        slices = answer_slices(tokenizer, self.tokens, self.eos_probability, self.finish, self.case["quote"], limits)
        result = {"case": self.case["prefix"], "arm": self.arm + self.tag, "token_ids": self.tokens,
                "answer": tokenizer.decode(self.tokens), "finish": self.finish,
                "eos_probability": self.eos_probability, "first_seconds_from_run": self.first_seconds,
                "attested_prefix_tokens": self.resume_length, "slices": slices}
        if self.tag:
            result["source_arm"] = self.arm
        if self.diagnostics:
            result["decoder_diagnostics"] = self.traces
        return result


def score_head(norm, head, hidden, eos, reply, position):
    logits = head(norm(hidden[:, -1]))[0].astype(mx.float32)
    token = int(mx.argmax(logits).item())
    p = mx.exp(mx.logsumexp(logits[eos]) - mx.logsumexp(logits)).item()
    if not math.isfinite(p):
        raise RuntimeError("Nonfinite EOS probability")
    if reply.diagnostics:
        lprob = logits - mx.logsumexp(logits)
        entropy = -mx.sum(mx.exp(lprob)*lprob).item()
        stats = reply.last_layer_stats[position]
        reply.traces.append({"entropy_nats":entropy,"final_hidden_rms":rms_scalar(hidden[:, -1]),**stats})
    return token, p


def rms_scalar(hidden):
    return mx.sqrt(mx.mean(hidden.astype(mx.float32)**2)).item()


def fork_frozen_cache(source, target):
    # Give a divergent KV update its own array handle and DeltaNet its own state list.
    target.state = tree_map(lambda value: mx.array(value) if isinstance(value,mx.array) else value, source.state)


def advance(replies, segments, reader, guard, arms, modules, label, prefill=False, trial=False, spool=None,
            lora_config=LORA, shared_histories=None):
    rewind_states = [[] for _ in replies]
    depth = replies[0].depth
    with staged_layers(range(depth), reader, prefetched=True) as staged:
        for index, raw in staged:
            layer = raw.block(index)
            last = index == depth - 1
            if last and "lora" in arms:
                layer = attach(layer, lora_config)
                base = tree_unflatten(snapshot(layer))
            transformed = []
            owners = {}
            for slot, (reply, sequence) in enumerate(zip(replies, segments, strict=True)):
                if last and "lora" in arms:
                    layer.update(arms["lora"] if reply.arm == "lora" else base)
                cache = reply.caches[index]
                if not last and shared_histories is not None:
                    key=shared_histories[slot]
                    if key in owners:
                        owner=owners[key]
                        fork_frozen_cache(replies[owner].caches[index],cache)
                        transformed.append(transformed[owner])
                        rewind_states[slot].append([])
                        continue
                    owners[key]=slot
                outputs, rollback = [], []
                if last and reply.diagnostics:
                    reply.last_layer_stats = []
                for i, hidden in enumerate(sequence):
                    entry = hidden[:, -1] if last and reply.diagnostics else None
                    if last and isinstance(modules.get(reply.arm), LegalSourceAttention):
                        module = modules[reply.arm]
                        first = 0
                        if prefill and i == 0:
                            reply.source = module.source(hidden, reply.span)
                            first = len(reply.prompt)-1
                        hidden = module.read(hidden, reply.source, first)
                    elif last and reply.arm in modules:
                        hidden = modules[reply.arm](hidden)
                    if entry is not None:
                        update = hidden[:, -1].astype(mx.float32)-entry.astype(mx.float32)
                        reply.last_layer_stats.append({"pre_adapter_hidden_rms":rms_scalar(entry),
                                                       "adapter_delta_rms":rms_scalar(update) if reply.arm in modules else None})
                    activation = step(layer, hidden, cache)
                    mx.eval(activation, cache.state)
                    outputs.append(activation)
                    if trial and i < len(sequence)-1:
                        saved = remember(cache)
                        rollback.append(spool.snapshot(saved) if spool else saved)
                transformed.append(outputs)
                rewind_states[slot].append(rollback)
            segments = transformed
            del layer, raw
            mx.clear_cache()
            if index % 8 == 0 or last:
                guard.check(f"{label}_{index}", health=index == 0)
    return segments, rewind_states


def previous_history(path, checkpoint, holdout):
    if path is None:
        return {}
    prior = json.loads(path.read_text())
    verified = prior.get("identity",{})
    if prior.get("holdout_sha256",verified.get("holdout_sha256")) != hashed(holdout):
        raise ValueError("Prior history belongs to a different source")
    if prior.get("checkpoint",verified.get("target")) != checkpoint.fingerprint:
        raise ValueError("Prior history belongs to different checkpoint metadata")
    shards = verified.get("resolved_shards",verified.get("shards"))
    if shards is not None and shards != checkpoint.file_paths:
        raise ValueError("Resolved target shards changed")
    return {(r["case"], r.get("source_arm",r["arm"])): r["token_ids"] for r in prior["responses"]}



def lookup_proposal(history, width):
    if not width:
        return []
    for order in range(min(12, len(history)//2), 2, -1):
        suffix = history[-order:]
        for offset in range(len(history)-2*order, -1, -1):
            if history[offset:offset+order] == suffix:
                end = offset+order
                return history[end:min(end+width,len(history)-order)]
    return []

def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if (args.draft or args.lookup) and len(args.arms) > 2:
        raise ValueError("Speculative snapshots are limited to two target streams per experiment")
    if (args.diagnostics or args.share_frozen_cache) and (args.draft or args.lookup):
        raise ValueError("Use ordinary greedy decoding for per-position diagnostics or shared history")
    begun = monotonic()
    with ExitStack() as stack:
        checkpoint = open_checkpoint(args.model)
        close = getattr(checkpoint, "close", None)
        if close is not None:
            stack.callback(close)
        guard = HostBudget(args.output.parent)
        tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
        eos = mx.array(sorted(tokenizer.eos_token_ids))
        variants, neural = load_arms(checkpoint, args.adapter, args.arms)
        lora_config = json.loads((args.adapter/"result.json").read_text())["recipe"].get("lora", LORA)
        held = json.loads(args.holdout.read_text())["cases"]
        case, = [c for c in held if c["prefix"] == args.case]
        if args.verdict_first:
            case = verdict_first_case(case)
        prompt = prompt_tokens(tokenizer, case)
        prompt_id = sha256(json.dumps(prompt).encode()).hexdigest()
        if args.prefix:
            before = json.loads(args.prefix.read_text())
            matched = before.get("identity",{}).get("prompt_ids_sha256")
            if ((matched is not None and matched != prompt_id)
                    or (args.verdict_first and matched is None)):
                raise ValueError("Cannot reuse a generation prefix with a different rendered prompt")
        span = source_span(tokenizer, case, prompt) if any(isinstance(m, LegalSourceAttention) for m in neural.values()) else None
        reader = StageReader(checkpoint, args.cache or args.adapter / "inference-cache", args.cache_mib)
        replies = [Reply(case, name, prompt, span, checkpoint.args.num_hidden_layers,args.diagnostics,args.arm_tag)
                   for name in args.arms]
        draft = Draft(args.draft, checkpoint.root / "tokenizer.json") if args.draft else None
        if draft:
            stack.callback(draft.close)
        norm, head = checkpoint.norm_and_head()
        known = previous_history(args.prefix, checkpoint, args.holdout)
        inputs = []
        traced = []
        for reply in replies:
            history = known[(reply.case["prefix"], reply.arm)] if args.prefix else []
            if len(history) >= args.max_tokens:
                raise ValueError("Use a larger budget than the supplied history")
            embedded = checkpoint.embedding([*prompt, *history[:-1]])
            size = len(prompt)
            inputs.append([embedded[:, :size], *(embedded[:, i:i+1] for i in range(size, embedded.shape[1]))])
            traced.append(history)
        shared = [tuple(history) for history in traced] if args.share_frozen_cache else None
        hidden, _ = advance(replies, inputs, reader, guard, variants, neural, "prefill", prefill=True,
                            lora_config=lora_config,shared_histories=shared)
        for reply, path, history in zip(replies, hidden, traced, strict=True):
            for i, tensor in enumerate(path):
                token, p = score_head(norm, head, tensor, eos,reply,i)
                if history and token != history[i]:
                    raise RuntimeError(f"{reply.key} prefix diverged at {i+1}: {token} != {history[i]}")
                reply.add(token, p, tokenizer.eos_token_ids)
            reply.resume_length = len(history)
            reply.first_seconds = round(monotonic()-begun, 3) if not history else None
        setup_seconds = monotonic()-begun
        totals = {"target_passes": 1, "proposed": 0, "accepted": 0, "continued_tokens": 0,
                  "spill_write_bytes": 0, "spill_read_bytes": 0}
        if draft:
            for reply in replies:
                if reply.finish == "running":
                    draft.send(reply.key, "init", history=[*prompt, *reply.tokens[:-1]])
        limits = sorted({min(args.max_tokens, n) for n in (128, 256, 512, 1024)})
        identity = {"holdout_sha256": hashed(args.holdout), "target": checkpoint.fingerprint,
                    "shards": checkpoint.file_paths, "tokenizer_sha256": hashed(checkpoint.root / "tokenizer.json"),
                    "prompt_ids_sha256": prompt_id,
                    "adapter_sha256": {a: hashed(args.adapter / a / "weights.safetensors") for a in variants},
                    "draft_sha256": draft.sha256 if draft else None, "prompt_lookup": args.lookup, "speculation_spill": args.spill,
                    "shared_frozen_cache":args.share_frozen_cache,
                    "prefix_report_sha256": hashed(args.prefix) if args.prefix else None}
        decode_started = monotonic()

        def report(state):
            temp = {"identity": identity, "case": args.case, "state": state, "verdict_first": args.verdict_first,
                    "prompt": tokenizer.decode(prompt), "max_tokens": args.max_tokens, "counters": totals,
                    "setup_seconds": setup_seconds, "decode_seconds": monotonic()-decode_started,
                    "elapsed_seconds": monotonic()-begun, "weight_io": reader.telemetry(),
                    "draft_peak_mib": draft.peak_mib if draft else 0.,
                    "responses": [reply.results(tokenizer, limits) for reply in replies]}
            if state == "complete":
                temp["memory"] = guard.check("v5_finished", health=True)
            atomic_json(args.output, temp)

        report("running")
        del hidden, inputs
        while active := [r for r in replies if r.finish == "running" and len(r.tokens) < args.max_tokens]:
            proposals = [[] for _ in active]
            if draft or args.lookup:
                for i, r in enumerate(active):
                    count = min(args.draft_tokens, args.max_tokens-len(r.tokens)-1)
                    if count:
                        proposals[i] = (draft.send(r.key, "propose", token=r.tokens[-1], count=count) if draft else
                                        lookup_proposal([*prompt, *r.tokens], count))
            ids = sorted({token for r, tail in zip(active, proposals, strict=True) for token in [r.tokens[-1], *tail]})
            _, values = checkpoint.embedding_table(ids)
            embeddings = {token: values[i:i+1][None] for i, token in enumerate(ids)}
            segment = [[embeddings[token] for token in [r.tokens[-1], *tail]]
                       for r, tail in zip(active, proposals, strict=True)]
            with ExitStack() as iteration:
                spool = TrialStore(args.output.parent) if args.spill and any(proposals) else None
                if spool:
                    iteration.callback(spool.close)
                shared = [tuple(reply.tokens) for reply in active] if args.share_frozen_cache else None
                chunk, recover = advance(active, segment, reader, guard, variants, neural, "target",
                                         trial=any(proposals), spool=spool,lora_config=lora_config,shared_histories=shared)
                totals["target_passes"] += 1
                for reply, candidate, states, tensors in zip(active, proposals, recover, chunk, strict=True):
                    accepted = consumed = 0
                    for pos, tensor in enumerate(tensors):
                        picked, probability = score_head(norm, head, tensor, eos,reply,pos)
                        reply.add(picked, probability, tokenizer.eos_token_ids)
                        totals["continued_tokens"] += 1
                        consumed += 1
                        agrees = pos < len(candidate) and picked == candidate[pos]
                        accepted += int(agrees)
                        if not agrees or reply.finish != "running":
                            break
                    if reply.finish == "running" and consumed < len(tensors):
                        unused = len(tensors)-consumed
                        for cache, snapshots in zip(reply.caches, states, strict=True):
                            saved = snapshots[consumed-1]
                            rewind(cache, spool.restore(saved) if spool else saved, unused)
                    if draft and candidate:
                        if reply.finish == "running":
                            draft.send(reply.key, "commit", consumed=consumed)
                        else:
                            draft.send(reply.key, "drop")
                    totals["proposed"] += len(candidate)
                    totals["accepted"] += accepted
                if spool:
                    totals["spill_write_bytes"] += spool.written
                    totals["spill_read_bytes"] += spool.read
            report("running")
            log(phase="v5_decode", sizes={r.arm: len(r.tokens) for r in replies}, counters=totals,
                seconds=round(monotonic()-begun, 2))
        for reply in replies:
            if reply.finish == "running":
                reply.finish = "length"
        report("complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "adapter", "holdout", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--case", required=True)
    cli.add_argument("--arms", nargs="+", required=True, choices=("base", "reasoning", "lora", "recurrent", "cross", "additive",
                                                                "source-v7", "source-v7-fixed"))
    cli.add_argument("--prefix", type=Path)
    cli.add_argument("--cache",type=Path)
    cli.add_argument("--arm-tag",default="")
    cli.add_argument("--diagnostics",action="store_true")
    cli.add_argument("--share-frozen-cache",action="store_true")
    cli.add_argument("--verdict-first", action="store_true")
    proposer = cli.add_mutually_exclusive_group()
    proposer.add_argument("--draft", type=Path)
    proposer.add_argument("--lookup", action="store_true")
    cli.add_argument("--spill",action="store_true")
    cli.add_argument("--draft-tokens", type=int, choices=(1, 2, 3), default=2)
    cli.add_argument("--max-tokens", type=int, metavar="2..1024", default=512)
    cli.add_argument("--cache-mib", type=int, default=6144)
    args = cli.parse_args()
    if not 2 <= args.max_tokens <= 1024:
        cli.error("--max-tokens must be between 2 and 1024")
    run(args)
