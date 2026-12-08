"""Read-only preflight and isolated MLX-LM probe for the pinned text-only Qwen4."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import resource
import shutil
import socket
import subprocess
from time import monotonic

from benchmarks.generation_metrics import answer_slices, repeated
from model.v4_prompts import prompt_tokens, verdict_first_case


GIB = 1024**3


def sysctl(key):
    return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", key], text=True, timeout=3).strip())


def verify_assets(bundle, model_dir, tokenizer_manifest):
    expected = {"config.json": bundle["config_sha256"],
                "model.safetensors.index.json": bundle["index_sha256"]}
    expected.update({name: row["sha256"] for name, row in tokenizer_manifest["files"].items()})
    config = json.loads((model_dir / "tokenizer_config.json").read_text())
    if config.get("auto_map"):
        raise ValueError("This MLX probe only runs the pinned native tokenizer")
    for name, checksum in expected.items():
        if sha256((model_dir / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{name} checksum mismatch")
    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    if set(weight_map.values()) != set(bundle["shards"]):
        raise ValueError("Weight index differs from the pinned manifest")
    if {path.name for path in model_dir.glob("model*.safetensors")} != set(bundle["shards"]):
        raise ValueError("On-disk model shard set differs from the pinned manifest")
    by_file = {filename: set() for filename in bundle["shards"]}
    for key, filename in weight_map.items():
        by_file[filename].add(key)
    for filename, size in bundle["shards"].items():
        path = model_dir / filename
        if path.stat().st_size != size:
            raise ValueError(f"{filename} is incomplete")
        with path.open("rb") as stream:
            if hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 1)
            digest = sha256()
            while chunk := stream.read(4 * 1024**2):
                digest.update(chunk)
            if digest.hexdigest() != bundle["weight_sha256"][filename]:
                raise ValueError(f"{filename} weight checksum mismatch")
            stream.seek(0)
            header_size = int.from_bytes(stream.read(8), "little")
            if not 1 <= header_size < 32 * 1024**2:
                raise ValueError(f"Bad safetensors header size in {filename}")
            header = json.loads(stream.read(header_size))
        names = set(header) - {"__metadata__"}
        if names != by_file[filename]:
            raise ValueError(f"{filename} tensor keys differ from the pinned index")
        offset = 0
        for start, end in sorted(header[key]["data_offsets"] for key in names):
            if start != offset or end < start:
                raise ValueError(f"Bad tensor layout in {filename}")
            offset = end
        if offset + 8 + header_size != size:
            raise ValueError(f"Incorrect tensor extent in {filename}")


def preflight(bundle, location):
    memory = sysctl("hw.memsize")
    pressure = sysctl("kern.memorystatus_vm_pressure_level")
    try:
        with socket.create_connection(("127.0.0.1", 8768), timeout=1):
            production_listener = True
    except ConnectionRefusedError:
        production_listener = False
    source_exists = location.is_dir()
    free = shutil.disk_usage(location if source_exists else location.parent).free
    min_memory = bundle["bytes_on_disk"] + 7 * GIB
    blocked = []
    if memory < min_memory:
        blocked.append("physical_memory_below_weights_plus_7_gib")
    if pressure != 1:
        blocked.append("macos_memory_pressure_is_not_normal")
    if production_listener:
        blocked.append("windex_legal_listener_is_active")
    if free < (5 * GIB if source_exists else bundle["bytes_on_disk"] + 5 * GIB):
        blocked.append("insufficient_scratch_space")
    if not source_exists:
        blocked.append("full_pinned_snapshot_is_missing")
    return {"memory_bytes": memory, "pressure": pressure, "free_disk_bytes": free,
            "model_disk_bytes": bundle["bytes_on_disk"], "min_estimated_physical_bytes": min_memory,
            "repo": bundle["repo"], "revision": bundle["revision"], "blocked": blocked}


def probe(args, report):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import make_prompt_cache

    case_data = args.cases.read_bytes()
    cases = json.loads(case_data)["cases"]
    if args.case:
        cases = [row for row in cases if row["prefix"] == args.case]
        if len(cases) != 1:
            raise ValueError("The selected case must identify one frozen source")
    report.update(holdout_sha256=sha256(case_data).hexdigest(), max_tokens=args.max_tokens,
                  verdict_first=args.verdict_first, selected_cases=[row["prefix"] for row in cases],
                  v5_trace=args.v5_trace, state="running")
    report["identity"] = {key: report[key] for key in ("holdout_sha256", "repo", "revision")}
    write_report(args.output, report)
    start = monotonic()
    mx.reset_peak_memory()
    model, tokenizer = load(str(args.snapshot), lazy=False, trust_remote_code=False,
                            tokenizer_config={"trust_remote_code": False})
    report["load_seconds"] = monotonic() - start
    report["mlx_peak_after_load_bytes"] = mx.get_peak_memory()
    eos = mx.array(sorted(tokenizer.eos_token_ids)) if args.v5_trace else None
    limits = sorted({min(args.max_tokens, cap) for cap in (128, 256, 512)})
    for row in cases:
        if args.verdict_first:
            row = verdict_first_case(row)
        tokens = prompt_tokens(tokenizer, row)
        cache = make_prompt_cache(model)
        started = monotonic()
        result = stream_generate(model, tokenizer, tokens, prompt_cache=cache, max_tokens=args.max_tokens)
        answer, first, final = [], None, None
        generated_ids, eos_probability = [], []
        finish = "length"
        for event in result:
            if first is None and event.text:
                first = monotonic() - started
            answer.append(event.text)
            final = event
            if args.v5_trace:
                eos_probability.append(mx.exp(event.logprobs[eos].astype(mx.float32)).sum().item())
                if int(event.token) in tokenizer.eos_token_ids:
                    finish = "eos"
                else:
                    generated_ids.append(int(event.token))
                    if repeated(generated_ids):
                        finish = "repetition"
                        result.close()
                        break
        payload = {"case": row["prefix"], "answer": "".join(answer), "first_visible_seconds": first,
                   "elapsed_seconds": monotonic() - started, "prompt_tokens": final.prompt_tokens,
                   "prompt_tps": final.prompt_tps, "generation_tokens": final.generation_tokens,
                   "generation_tps": final.generation_tps, "finish": final.finish_reason,
                   "cache_types": [type(entry).__name__ for entry in cache],
                   "mlx_peak_bytes": mx.get_peak_memory(),
                   "rss_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "memory_pressure": sysctl("kern.memorystatus_vm_pressure_level")}
        payload["exact_requested_quote"] = row["quote"] in payload["answer"]
        if args.v5_trace:
            text = tokenizer.decode(generated_ids)
            slices = answer_slices(tokenizer, generated_ids, eos_probability, finish, row["quote"], limits)
            payload.update(answer=text, exact_requested_quote=row["quote"] in text, finish=finish,
                           generation_tokens=len(generated_ids))
            report.setdefault("responses", []).append({"case": row["prefix"], "arm": getattr(args, "arm", "qwen4"), "answer": text,
                "token_ids": generated_ids, "eos_probability": eos_probability, "finish": finish, "slices": slices})
        report.setdefault("cases", []).append(payload)
        write_report(args.output, report)
        if payload["memory_pressure"] != 1:
            raise RuntimeError("macOS pressure increased")
    report["generation_complete"] = True
    report["state"] = "complete"
    write_report(args.output, report)


def write_report(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for item in ("catalog", "tokenizer_manifest", "snapshot", "cases", "output"):
        cli.add_argument(item, type=Path)
    cli.add_argument("--probe", action="store_true")
    cli.add_argument("--case", help="Run only the selected case prefix")
    cli.add_argument("--verdict-first", action="store_true")
    cli.add_argument("--v5-trace", action="store_true", help="Use V5 repetition stop, EOS trace and answer slices")
    cli.add_argument("--max-tokens", type=int, choices=range(16, 513), default=128)
    args = cli.parse_args()
    bundle = json.loads(args.catalog.read_text())[0]
    tokenizer_manifest = json.loads(args.tokenizer_manifest.read_text())["bundles"][bundle["repo"]]
    report = preflight(bundle, args.snapshot.resolve())
    report["generation_complete"] = False
    write_report(args.output, report)
    if args.probe:
        if report["blocked"]:
            raise SystemExit("Qwen4 launch blocked by the recorded preflight checks")
        verify_assets(bundle, args.snapshot, tokenizer_manifest)
        report["weight_layout_verified"] = True
        write_report(args.output, report)
        probe(args, report)
