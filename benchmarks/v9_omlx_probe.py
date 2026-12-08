"""Measure the actual oMLX loader and generation inside the supervised process."""
import json
import os
from pathlib import Path
import re
import signal
import sys
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen

from scripts.guard_experiment import sample, swap_mib
from scripts.v9_memory_budget import MIB, decide

PORT = 18769
ROOT = Path.cwd()
MODEL = "qwen4-oQ3e"


def request(path, data=None, timeout=10):
    body = json.dumps(data).encode() if data is not None else None
    return urlopen(Request(f"http://127.0.0.1:{PORT}{path}", data=body,
                           headers={"Content-Type": "application/json"}), timeout=timeout)


def write(value):
    temporary = ROOT / "omlx-probe.tmp"
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(ROOT / "omlx-probe.json")


def calibrate(target):
    prefix = "Это учебный абзац для измерения ёмкости контекста. "
    suffix = "\nОдним коротким предложением по-русски объясни, что измеряет этот запрос."
    lo, hi = 0, target
    best = None
    while lo <= hi:
        copies = (lo + hi) // 2
        messages = [{"role": "user", "content": prefix * copies + suffix}]
        with request("/v1/tokenize", {"model": MODEL, "messages": messages,
                                      "chat_template_kwargs": {"enable_thinking": False}}, timeout=180) as r:
            count = json.load(r)["count"]
        if count <= target:
            best = (messages, count)
            lo = copies + 1
        else:
            hi = copies - 1
    if best is None or target - best[1] > 16:
        raise ValueError(f"Unable to calibrate context near {target}")
    return best


def run(base):
    from mlx import core as mx
    report = {"state": "starting", "memory_before_load": sample(os.getpid(), base),
              "device": mx.device_info(), "contexts": []}
    try:
        # Keep the stage cap independent from the model's training context.
        for _ in range(120):
            try:
                with request("/v1/models") as response:
                    models = json.load(response)["data"]
                if any(row["id"] == MODEL for row in models):
                    break
            except OSError:
                pass
            sleep(.5)
        else:
            raise TimeoutError("oMLX discovery did not expose the pinned model")
        report["state"] = "generating"
        write(report)
        text_config = json.loads((ROOT / "models" / MODEL / "config.json").read_bytes())["text_config"]
        # Conservative dense KV allowance. Specialized QSA/indexer buffers and
        # actual allocations are measured separately by the runtime.
        dense_kv_per_token = (4 * text_config["num_hidden_layers"] *
                              text_config["num_key_value_heads"] * text_config["head_dim"])
        for target, limit in ((512, 1), (512, 32), (512, 128), (512, 512), (4096, 128), (8192, 128), (16384, 128)):
            if target > 512:
                margin = sample(os.getpid(), base)
                decision = decide(margin, estimated_remaining_mib=0, next_kv_mib=target*dense_kv_per_token/MIB,
                                  rss_limit_mib=30000, swap_growth_mib=128)
                if decision.action != "continue":
                    report["state"] = "held_before_context_growth"
                    report["admission_margin"] = {**margin, "decision": decision.reason}
                    break
            preparation = monotonic()
            mx.reset_peak_memory()
            messages, measured_tokens = calibrate(target)
            if limit == 1:
                report["first_calibration_including_load_seconds"] = monotonic()-preparation
                report["post_load"] = {"watchdog": sample(os.getpid(), base),
                                       "mlx_active_bytes": mx.get_active_memory(),
                                       "mlx_peak_bytes": mx.get_peak_memory()}
                write(report)
            started = monotonic()
            mx.reset_peak_memory()
            content, usage, first = [], {}, None
            with request("/v1/chat/completions", {
                "model": MODEL, "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.0, "max_tokens": limit,
                "stream": True, "stream_options": {"include_usage": True},
            }, timeout=240) as response:
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    chunk = line[6:].strip()
                    if chunk == b"[DONE]":
                        break
                    event = json.loads(chunk)
                    if event.get("error"):
                        raise RuntimeError(str(event["error"]))
                    usage.update(event.get("usage") or {})
                    for choice in event.get("choices", []):
                        if visible := choice.get("delta", {}).get("content"):
                            if first is None:
                                first = monotonic() - started
                            content.append(visible)
            answer = "".join(content)
            with request("/api/status") as response:
                metrics = json.load(response)
            snapshot = {"completion_limit": limit, "target_prompt_tokens": target, "tokenized_prompt_tokens": measured_tokens,
                        "answer": answer, "usage": usage,
                        "server_prefill_tps_aggregate": metrics.get("avg_prefill_tps"),
                        "server_generation_tps_aggregate": metrics.get("avg_generation_tps"),
                        "visible_ttft_seconds": first, "seconds": monotonic()-started,
                        "mlx_active_bytes": mx.get_active_memory(), "mlx_peak_bytes": mx.get_peak_memory(),
                        "watchdog": sample(os.getpid(), base)}
            report["contexts"].append(snapshot)
            write(report)
            if (not answer or (limit > 1 and not re.search("[А-Яа-яЁё]", answer))
                    or re.search("[\u3400-\u9fff]", answer)):
                raise ValueError("No visible Russian answer or unexpected Han characters")
        else:
            report["state"] = "complete"
    except Exception as error:
        report.update(state="failed", error=f"{type(error).__name__}: {error}")
    finally:
        write(report)
        os.kill(os.getpid(), signal.SIGTERM)


def main():
    verified = json.loads((ROOT / "qwen4-verified.json").read_bytes())
    if verified["revision"] != "95e250a45e26d247056b33964ccea908bc3ac1cf":
        raise ValueError("Unexpected revision receipt")
    shards = {name: row for name, row in verified["files"].items() if name.endswith(".safetensors")}
    if len(shards) != 7 or any((ROOT / "models" / MODEL / name).stat().st_size != meta["size"]
                              for name, meta in shards.items()):
        raise ValueError("Incomplete checkpoint")
    base = swap_mib()
    from omlx.cli import main as serve
    sys.argv = ["omlx", "serve", "--model-dir", str(ROOT / "models"), "--base-path", str(ROOT / "omlx-state"),
                "--host", "127.0.0.1", "--port", str(PORT), "--max-concurrent-requests", "1",
                "--memory-guard", "safe", "--no-cache", "--headless"]
    Thread(target=run, args=(base,), daemon=True).start()
    serve()


if __name__ == "__main__":
    main()
