"""Measure the actual oMLX loader and generation inside the supervised process."""
import json
import os
from pathlib import Path
from hashlib import sha256
import re
import signal
import sys
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen

from scripts.guard_experiment import sample, swap_mib

PORT = 18769
ROOT = Path.cwd()
MODEL = "qwen4-oQ3e"
ARM = "mtp-on" if "--mtp" in sys.argv else "mtp-off"


def request(path, data=None, timeout=10):
    body = json.dumps(data).encode() if data is not None else None
    return urlopen(Request(f"http://127.0.0.1:{PORT}{path}", data=body,
                           headers={"Content-Type": "application/json"}), timeout=timeout)


def write(value):
    temporary = ROOT / f"v10-{ARM}.tmp"
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(ROOT / f"v10-{ARM}.json")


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
        data = (ROOT / "data-v8/court-pilot.json").read_bytes()
        if sha256(data).hexdigest() != "8f7842f017484158cce129b96492f37036b50ed964405ab27349b9fae6a39b3a":
            raise ValueError("Unexpected public cases")
        cases = json.loads(data)["cases"]
        report["arm"] = ARM
        report["memory_after_discovery"] = sample(os.getpid(), base)
        from model.v4_prompts import SYSTEM
        for row in cases:
            margin = sample(os.getpid(), base)
            if margin["pressure"] != 1 or margin["free_percent"] < 33 or margin["swap_delta_mib"] > 64:
                report["state"] = "held_before_legal_case"
                report["admission_margin"] = margin
                break
            limit = 512
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Выдержка из источника:\n{row['document']}\n\nЗадача: {row['question']}"}]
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
            snapshot = {"completion_limit": limit, "case": row["prefix"], "exact_canonical_quote": row["quote"] in answer,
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
            if ARM == "mtp-off":
                from benchmarks.v10_pointer import choose

                def call(prompt):
                    with request("/v1/chat/completions", {
                        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
                        "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.0,
                        "max_tokens": 64,
                    }, timeout=90) as response:
                        return json.load(response)["choices"][0]["message"]["content"]

                report["pointer_cases"] = []
                for row in cases[:3]:
                    for strategy in ("prepared", "offsets", "hybrid"):
                        try:
                            result = choose(call, row, strategy)
                        except (ValueError, KeyError, TypeError, OSError) as exc:
                            result = {"error": str(exc)}
                        report["pointer_cases"].append({"case": row["prefix"], "strategy": strategy, **result})
                        write(report)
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
    from omlx.model_settings import ModelSettings, ModelSettingsManager
    manager = ModelSettingsManager(ROOT / "omlx-state")
    manager.set_settings(MODEL, ModelSettings(qwen4_ple_ssd_offload=True, mtp_enabled=ARM == "mtp-on",
                                             trust_remote_code=True))
    sys.argv = ["omlx", "serve", "--model-dir", str(ROOT / "models"), "--base-path", str(ROOT / "omlx-state"),
                "--host", "127.0.0.1", "--port", str(PORT), "--max-concurrent-requests", "1",
                "--memory-guard", "safe", "--no-cache", "--headless"]
    Thread(target=run, args=(base,), daemon=True).start()
    serve()


if __name__ == "__main__":
    main()
