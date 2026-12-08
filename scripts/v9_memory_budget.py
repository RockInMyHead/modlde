"""Read-only macOS memory telemetry and laboratory admission decisions."""
import argparse
from dataclasses import asdict, dataclass
import json
import re
import subprocess

from scripts.guard_experiment import sample, swap_mib

MIB = 1024**2


def vm_pages(output):
    page_size = int(re.search(r"page size of (\d+) bytes", output)[1])
    pages = {name.lower(): int(value) for name, value in re.findall(r"^([^:\n]+):\s*(\d+)\.", output, re.M)}
    return {name: pages[key] * page_size for name, key in {
        "physical_free_bytes": "pages free", "inactive_bytes": "pages inactive",
        "speculative_bytes": "pages speculative", "purgeable_bytes": "pages purgeable",
        "wired_bytes": "pages wired down", "file_backed_bytes": "file-backed pages",
        "compressor_bytes": "pages occupied by compressor",
    }.items()}


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str


def decide(check, *, estimated_remaining_mib, next_kv_mib, rss_limit_mib, swap_growth_mib):
    """Use staged admission and retain the existing default stop threshold."""
    if check["pressure"] > 2:
        return Decision("abort", "critical_system_pressure")
    if check["swap_delta_mib"] > swap_growth_mib:
        return Decision("abort", "swap_growth")
    if check["rss_mib"] > rss_limit_mib:
        return Decision("abort", "resident_limit")
    if check["pressure"] != 1 or check["free_percent"] < 30:
        return Decision("abort", "existing_watchdog_threshold")
    if check["rss_mib"] + estimated_remaining_mib + next_kv_mib > rss_limit_mib:
        return Decision("hold", "estimated_stage_exceeds_rss_budget")
    if check["free_percent"] < 40 or check["swap_delta_mib"] > swap_growth_mib / 2:
        return Decision("warn", "low_margin")
    return Decision("continue", "inside_budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--rss-limit-mib", type=float, default=30000)
    args = parser.parse_args()
    base = swap_mib()
    measurements = sample(args.pid, base)
    if measurements is None:
        raise SystemExit("Process unavailable")
    measurements["swap_used_mib"] = base
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=3)
    print(json.dumps({"watchdog": measurements, "vm_stat": vm_pages(vm),
                      "decision": asdict(decide(measurements, estimated_remaining_mib=0, next_kv_mib=0,
                                                rss_limit_mib=args.rss_limit_mib, swap_growth_mib=128))},
                     indent=2))


if __name__ == "__main__":
    main()
