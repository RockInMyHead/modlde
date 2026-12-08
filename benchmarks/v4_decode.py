"""Generate open answers from the same streamed native 27B checkpoint."""
import argparse
from dataclasses import dataclass, field
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_unflatten

from benchmarks.generation_metrics import repeated
from model.cross_attention_v4 import LegalSourceAttention
from model.source_reasoning_v7 import SourceReasoningV7
from model.stream27 import MIB, load_tokenizer, log, new_cache, open_checkpoint, step
from model.stream_engine import HostBudget, StagedNativeBlock, atomic_json, fetch_native_block, staged_layers
from model.train27 import attach, snapshot
from model.training_v4 import LORA, ReasoningV4, hashed, source_span
from model.v4_prompts import prompt_tokens


class StageReader:
    """Bounded SSD cache for immutable tensors and an asynchronous next-stage buffer."""

    def __init__(self, checkpoint, location, cache_mib):
        self.checkpoint = checkpoint
        self.root = location / checkpoint.fingerprint
        self.max_bytes = cache_mib * MIB
        self.root.mkdir(parents=True, exist_ok=True)
        self.network_bytes = self.disk_read = self.disk_written = 0

    def __call__(self, index):
        descriptors = {key: self.checkpoint.table[key][2:] for key in self.checkpoint.groups[index]}
        length = sum(size for _, _, size in descriptors.values())
        path = self.root / f"{index:02}.bin"
        if path.is_file() and path.stat().st_size == length:
            with path.open("rb", buffering=0) as stream:
                fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 1)
                entries = {key: (shape, dtype, stream.read(size)) for key, (shape, dtype, size) in descriptors.items()}
            self.disk_read += length
            return StagedNativeBlock(self.checkpoint, index, entries)

        layer = fetch_native_block(self.checkpoint, index)
        self.network_bytes += length
        cached_size = sum(file.stat().st_size for file in self.root.glob("*.bin"))
        room = min(self.max_bytes - cached_size, shutil.disk_usage(self.root).free - 2048 * MIB)
        if length <= room:
            temporary = None
            try:
                with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 1)
                    for _, _, data in layer.entries.values():
                        stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
                self.disk_written += length
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return layer

    def telemetry(self):
        return {"staged_weight_bytes": self.network_bytes, "disk_weight_read_bytes": self.disk_read,
                "disk_weight_write_bytes": self.disk_written}


@dataclass
class Stream:
    case: dict
    arm: str
    prompt: list
    n_layers: int
    source_span: tuple | None = None
    tokens: list = field(default_factory=list)
    first_token_seconds: float | None = None
    finish: str = "running"

    def __post_init__(self):
        self.cache = [new_cache(i) for i in range(self.n_layers)]
        self.evidence = None

    def report(self, tokenizer):
        answer = tokenizer.decode(self.tokens)
        return {"case": self.case["prefix"], "arm": self.arm, "answer": answer, "token_ids": self.tokens,
                "prompt_tokens": len(self.prompt), "first_token_seconds": self.first_token_seconds,
                "exact_requested_quote": self.case["quote"] in answer, "finish": self.finish}


def load_arms(checkpoint, adapter, names):
    settings = json.loads((adapter / "result.json").read_text())
    if settings["recipe"]["model"] != checkpoint.fingerprint:
        raise ValueError("Adapter is bound to another base checkpoint")
    weights, modules = {}, {}
    for name in set(names) - {"base"}:
        path = adapter / name / "weights.safetensors"
        if hashed(path) != settings["arms"][name]["selected_sha256"]:
            raise ValueError(f"{name} checkpoint checksum changed")
        weights[name] = tree_unflatten(mx.load(str(path)))
        if name != "lora":
            hidden = checkpoint.args.hidden_size
            if name in ("source-v7", "source-v7-fixed"):
                module = SourceReasoningV7(hidden, width=settings["recipe"]["source_width"],
                                          passes=settings["recipe"]["source_passes"],
                                          fixed_input=name == "source-v7-fixed")
            elif name == "cross":
                module = LegalSourceAttention(hidden)
            else:
                module = ReasoningV4(hidden, width=settings["recipe"].get("recurrent_width",128),
                                     iterations=1 if name == "reasoning" else settings["recipe"].get("recurrent_iterations",2),
                                     fixed_input=name == "additive")
            module.update(weights[name])
            modules[name] = module
    return weights, modules



def advance(active, segments, reader, guard, arms, modules, starts_with_prompt, label):
    count = active[0].n_layers
    with staged_layers(range(count), reader, prefetched=True) as staged:
        for index, raw in staged:
            native = raw.block(index)
            terminal = index == count - 1
            if terminal and "lora" in arms:
                native = attach(native, LORA)
                base = tree_unflatten(snapshot(native))
            following = []
            for stream, sequence in zip(active, segments, strict=True):
                if terminal and "lora" in arms:
                    native.update(arms["lora"] if stream.arm == "lora" else base)
                cache = stream.cache[index]
                outputs = []
                for number, h in enumerate(sequence):
                    if terminal and stream.arm == "cross":
                        attention = modules["cross"]
                        first = 0
                        if starts_with_prompt and not number:
                            stream.evidence = attention.source(h, stream.source_span)
                            first = len(stream.prompt) - 1
                        h = attention.read(h, stream.evidence, first)
                    elif terminal and stream.arm in modules:
                        h = modules[stream.arm](h)
                    activation = step(native, h, cache)
                    mx.eval(activation, cache.state)
                    outputs.append(activation)
                following.append(outputs)
            segments = following
            del native, raw
            mx.clear_cache()
            if index % 8 == 0:
                guard.check(f"{label}_layer_{index}", health=index == 0)
    return segments


def restore(path, streams, checkpoint, identity, guard, reader, arms, modules):
    prior = json.loads(path.read_text())
    if prior.get("identity") != identity:
        raise ValueError("Generation history belongs to different weights or cases")
    responses = {(entry["case"], entry["arm"]): entry for entry in prior["responses"]}
    if {(stream.case["prefix"], stream.arm) for stream in streams} != responses.keys():
        raise ValueError("Generation history contains different cases or variants")
    active = []
    for stream in streams:
        entry = responses[stream.case["prefix"], stream.arm]
        stream.tokens = entry["token_ids"]
        stream.finish = entry["finish"]
        stream.first_token_seconds = entry["first_token_seconds"]
        if stream.finish in ("running", "length"):
            stream.finish = "running"
            if len(stream.tokens) != prior["steps"]:
                raise ValueError("Different token offsets in active decode streams")
            active.append(stream)
        else:
            stream.cache.clear()
    if active:
        segments = []
        for stream in active:
            embedded = checkpoint.embedding([*stream.prompt, *stream.tokens[:-1]])
            prompt_end = len(stream.prompt)
            segments.append([embedded[:, :prompt_end], *(embedded[:, i:i+1]
                            for i in range(prompt_end, embedded.shape[1]))])
        advance(active, segments, reader, guard, arms, modules, starts_with_prompt=True, label="restore_decode")
    return prior["steps"], prior["seconds"]

def run(args):
    started = monotonic()
    if args.output.exists() and (args.resume is None or args.output.resolve() != args.resume.resolve()):
        raise FileExistsError("Output exists. Choose another report path or explicitly resume that report.")
    checkpoint = open_checkpoint(args.model)
    guard = HostBudget(args.output.parent)
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    arms, modules = load_arms(checkpoint, args.adapter, args.arms)
    snapshot_bytes = args.holdout.read_bytes()
    identity = {"holdout_sha256": sha256(snapshot_bytes).hexdigest(),
                "checkpoint": checkpoint.fingerprint, "resolved_shards": checkpoint.file_paths,
                "adapter_sha256": {name: hashed(args.adapter / name / "weights.safetensors") for name in arms},
                "prompt_version": 1}
    data = json.loads(snapshot_bytes)["cases"]
    cases = [case for case in data if not args.cases or case["prefix"] in args.cases]
    if not cases or args.cases and len(cases) != len(args.cases):
        raise ValueError("Unknown holdout case or empty selection")
    reader = StageReader(checkpoint, args.adapter / "inference-cache", args.cache_mib)
    norm, head = checkpoint.norm_and_head()
    count = checkpoint.args.num_hidden_layers
    streams = []
    for case in cases:
        prompt = prompt_tokens(tokenizer, case)
        span = source_span(tokenizer, case, prompt) if "cross" in modules else None
        streams.extend(Stream(case, name, prompt, count, source_span=span) for name in args.arms)
    position_start, elapsed_before = 0, 0.
    if args.resume is not None:
        position_start, elapsed_before = restore(args.resume, streams, checkpoint, identity,
                                                 guard, reader, arms, modules)
        if position_start >= args.max_tokens:
            raise ValueError("Max length must extend the checkpoint")
    previous = monotonic()
    report = None
    for position in range(position_start, args.max_tokens):
        active = [stream for stream in streams if stream.finish == "running"]
        if not active:
            break
        if not position:
            embeds = {stream.case["prefix"]: checkpoint.embedding(stream.prompt)
                      for stream in streams if stream.arm == args.arms[0]}
        else:
            ids = sorted({stream.tokens[-1] for stream in active})
            _, projection = checkpoint.embedding_table(ids)
            embeds = {token: projection[i:i + 1][None] for i, token in enumerate(ids)}
        segments = [[embeds[stream.tokens[-1] if position else stream.case["prefix"]]] for stream in active]
        hidden = [sequence[0] for sequence in advance(
            active, segments, reader, guard, arms, modules, starts_with_prompt=not position, label=f"decode_{position}")]
        for stream, h in zip(active, hidden, strict=True):
            token = int(mx.argmax(head(norm(h[:, -1]))[0]).item())
            if not position:
                stream.first_token_seconds = round(monotonic() - started, 3)
            if token in tokenizer.eos_token_ids:
                stream.finish = "eos"
            else:
                stream.tokens.append(token)
                if repeated(stream.tokens):
                    stream.finish = "repetition"
            if stream.finish != "running":
                stream.cache.clear()
                stream.evidence = None
        report = {"holdout_sha256": identity["holdout_sha256"], "identity": identity,
                  "checkpoint": checkpoint.fingerprint, "state": "running", "decoder": "native greedy with separate caches",
                  "max_tokens": args.max_tokens, "steps": position + 1,
                  "seconds": round(elapsed_before + monotonic() - started, 3), "weight_io": reader.telemetry(),
                  "responses": [stream.report(tokenizer) for stream in streams]}
        atomic_json(args.output, report)
        log(phase="decode_v4", step=position + 1, active=len(active), seconds=round(monotonic() - previous, 3),
            answers=[{"case": stream.case["prefix"], "arm": stream.arm, "finish": stream.finish,
                      "last": tokenizer.decode(stream.tokens[-15:])} for stream in streams])
        previous = monotonic()
    if report is None:
        raise ValueError("Every resumed stream already ended")
    for stream in streams:
        if stream.finish == "running":
            stream.finish = "length"
    report["responses"] = [stream.report(tokenizer) for stream in streams]
    report["state"] = "complete"
    report["memory"] = guard.check("v4_free_decode_finished", health=True)
    atomic_json(args.output, report)
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "adapter", "holdout", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--cases", nargs="+")
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--arms", nargs="+", choices=("base", "reasoning", "lora", "recurrent", "cross", "additive"),
                     default=("base", "reasoning", "lora", "recurrent"))
    cli.add_argument("--cache-mib", type=int, default=6144)
    cli.add_argument("--max-tokens", type=int, choices=range(1, 513), default=128)
    run(cli.parse_args())
