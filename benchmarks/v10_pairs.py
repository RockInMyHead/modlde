"""Summarize measured paired MTP runs, using per-request usage and timing."""
import json
from pathlib import Path
from statistics import median
import sys


def index(report):
    return {row["case"]: row for row in report["contexts"]}


def decode_rate(row):
    total = row["usage"].get("completion_tokens")
    ttft = row["visible_ttft_seconds"]
    if total is None or total <= 1 or ttft is None or row["seconds"] <= ttft:
        return None
    return (total - 1) / (row["seconds"] - ttft)


def main(off_path, on_path, destination):
    off, on = [json.loads(p.read_bytes()) for p in (off_path, on_path)]
    left, right = index(off), index(on)
    cases = left.keys() & right.keys()
    measures = []
    for case in sorted(cases):
        a,b = left[case],right[case]
        measures.append({"case": case, "same_text":a["answer"]==b["answer"],
                         "off_quote": a["exact_canonical_quote"], "on_quote": b["exact_canonical_quote"],
                         "off_ttft": a["visible_ttft_seconds"], "on_ttft": b["visible_ttft_seconds"],
                         "off_tokens_per_second": decode_rate(a), "on_tokens_per_second":decode_rate(b),
                         "off_peak_bytes": a["mlx_peak_bytes"], "on_peak_bytes": b["mlx_peak_bytes"]})
    values = {key: median(nums) if (nums := [r[key] for r in measures if r[key] is not None]) else None
              for key in ("off_ttft","on_ttft","off_tokens_per_second","on_tokens_per_second",
                          "off_peak_bytes","on_peak_bytes")}
    destination.write_text(json.dumps({"paired":len(cases), "off_state":off["state"], "on_state":on["state"],
                                      "medians":values, "cases":measures}, ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
