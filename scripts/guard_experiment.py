"""Supervise the laboratory child process independently of MLX evaluation."""
import argparse
import json
import os
import re
import signal
import subprocess
from time import monotonic


def sysctl(key):
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", key], text=True, timeout=3).strip()


def swap_mib():
    amount, units = re.search(r"used\s*=\s*([0-9.]+)([KMG])", sysctl("vm.swapusage")).groups()
    return float(amount) * {"K": 1 / 1024, "M": 1, "G": 1024}[units]


def sample(pid, base):
    peak = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(pid)], text=True,
                          capture_output=True, timeout=3, check=False)
    if not peak.stdout.strip():
        return None
    available = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=3)
    return {
        "rss_mib": int(peak.stdout) / 1024,
        "pressure": int(sysctl("kern.memorystatus_vm_pressure_level")),
        "free_percent": int(re.search(r"free percentage:\s*(\d+)%", available)[1]),
        "swap_delta_mib": round(swap_mib() - base, 2),
    }


def over_budget(check, rss_mib, swap_limit_mib):
    return (check["pressure"] != 1 or check["free_percent"] < 30
            or check["swap_delta_mib"] > swap_limit_mib or check["rss_mib"] > rss_mib)


def stop_owned(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=3)
        except ProcessLookupError:
            child.wait()
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def main(args):
    base = swap_mib()
    started = monotonic()
    child = subprocess.Popen(args.command, start_new_session=True)
    max_rss = 0.0

    def interrupt(sig, _):
        raise InterruptedError(sig)

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        while True:
            try:
                status = child.wait(timeout=0.5)
                print(json.dumps({"phase": "watchdog_exit", "exit_code": status,
                                  "largest_sample_rss_mib": max_rss, "seconds": round(monotonic() - started, 2)}),
                      flush=True)
                return status
            except subprocess.TimeoutExpired:
                pass
            check = sample(child.pid, base)
            if check is None:
                continue
            max_rss = max(max_rss, check["rss_mib"])
            if over_budget(check, args.rss_mib, args.swap_mib):
                print(json.dumps({"phase": "watchdog_stop", **check}), flush=True)
                stop_owned(child)
                return 1
    except InterruptedError as error:
        return 128 + error.args[0]
    finally:
        try:
            stop_owned(child)
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--rss-mib", type=int, default=5120)
    cli.add_argument("--swap-mib", type=int, default=128)
    cli.add_argument("command", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    if not args.command:
        cli.error("Supply the local laboratory command")
    raise SystemExit(main(args))
