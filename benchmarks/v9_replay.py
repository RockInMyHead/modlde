"""Replay frozen public cases against an isolated, instrumented chat copy."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep
from urllib.request import Request, urlopen

from scripts.guard_experiment import over_budget, sample, swap_mib

PORT = 18768


def replay(cases, child, rss_mib, before):
    started = monotonic()
    for _ in range(120):
        monitor(child, rss_mib, before)
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/status", timeout=1) as response:
                if json.load(response)["ready"]:
                    break
        except OSError:
            pass
        sleep(.5)
    else:
        raise TimeoutError("Isolated chat failed to start")
    for row in cases:
        monitor(child, rss_mib, before)
        query = {"question": row["question"], "document": row["document"], "limit": 512,
                 "think": False, "history": [], "auto_web": False}
        request = Request(f"http://127.0.0.1:{PORT}/chat", data=json.dumps(query).encode(),
                          headers={"Content-Type": "application/json"})
        began = monotonic()
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
        print(json.dumps({"id": row["prefix"], "wall_seconds": monotonic()-began, "result": result},
                         ensure_ascii=False), flush=True)
    print(json.dumps({"state": "complete", "seconds": monotonic()-started}), flush=True)


def monitor(child, rss, before):
    if child.poll() is not None:
        raise RuntimeError(f"Chat exited: {child.returncode}")
    metrics = sample(child.pid, before)
    if metrics is None or over_budget(metrics, rss, 128):
        raise RuntimeError(f"Replay watchdog: {metrics}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=lambda value: Path(value).resolve())
    parser.add_argument("cases", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    frozen = args.cases.read_bytes()
    if sha256(frozen).hexdigest() != "8f7842f017484158cce129b96492f37036b50ed964405ab27349b9fae6a39b3a":
        raise ValueError("Unexpected public replay dataset")
    lab = Path.cwd()
    root = args.production
    app = root / "app"
    cwd = lab / "replay"
    before = swap_mib()
    python = root / "venv/bin/python"
    command = [str(python), "-Bu", "chat27.py", str(root / "model27-current"), str(app / "bundle"),
               "--single-mac", "--port", str(PORT), "--doc-cached", "--neural-draft", str(root / "draft2"),
               "--draft-fast", "--draft-depth", "2", "--act-excerpts", "--full-acts",
               "--short-draft", "--verified-dating"]
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(cwd), "HF_HUB_OFFLINE": "1",
           "VINDEX_PILOT_LAW": str(app / "recovery"), "VINDEX_V9_PUBLIC_CASES": str(args.cases),
           "VINDEX_V9_TRACE": str(cwd / "trace.jsonl")}
    with (cwd / "server.log").open("x") as log:
        # Keep the server in the maintenance process group so its watchdog owns both processes.
        child = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            replay(json.loads(frozen)["cases"], child, 30000, before)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


if __name__ == "__main__":
    main()
