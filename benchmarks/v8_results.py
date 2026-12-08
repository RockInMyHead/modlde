"""Summarize measured service results separately from model-quality comparisons."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from benchmarks.v4_qwen4 import write_report


def read(path):
    return json.loads(path.read_bytes())


def qwen_attempt(report, log):
    state = read(report)
    events = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
    return {"returned_cases": len(state.get("cases", [])), "load_seconds": state.get("load_seconds"),
            "complete": state["generation_complete"], "weights_verified": state.get("weight_layout_verified"),
            "events": events}


def score_http(chat, sources):
    rows = []
    for case in chat["cases"]:
        metrics = {"id": case["id"], "wall_seconds": case["wall_seconds"]}
        if "error" in case:
            rows.append({**metrics, "state": "http_error", "error": case["error"]})
            continue
        result = case["result"]
        document = sources[case["id"]]["document"]
        citation = result.get("citation") or {}
        quote = citation.get("text")
        offset_matches = bool(quote and quote == document[citation["start"]:citation["end"]])
        rows.append({**metrics, "state": "rejected" if result.get("rejected") else "visible",
                     "generated_tokens": result.get("tokens"), "server_ttft_seconds": result.get("ttft"),
                     "generation_tps": result.get("tps"), "finish": result.get("finish_reason"),
                     "canonical_quote_in_answer": case["literal_requested_quote"],
                     "structured_quote_is_literal": offset_matches,
                     "quote_only_after_failed_explanation": result.get("consultation_fallback", False),
                     "answer": result.get("answer"), "quote": quote})
    return {"state": chat["state"], "cases": rows,
            "rejected": sum(row["state"] == "rejected" for row in rows),
            "http_errors": sum(row["state"] == "http_error" for row in rows),
            "visible": sum(row["state"] == "visible" for row in rows),
            "structured_literal_quotes": sum(row.get("structured_quote_is_literal", False) for row in rows),
            "full_canonical_quotes": sum(row.get("canonical_quote_in_answer", False) for row in rows),
            "median_wall_seconds": median(row["wall_seconds"] for row in rows) if rows else None,
            "median_server_ttft_seconds": median_present(rows, "server_ttft_seconds"),
            "median_generation_tps": median_present(rows, "generation_tps"),
            "raw_model_quality": None}


def median_present(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return median(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    digest = sha256(args.cases.read_bytes()).hexdigest()
    cases = read(args.cases)["cases"]
    chat = read(args.data / "active-http.json")
    if chat["holdout_sha256"] != digest or [r["prefix"] for r in cases[:len(chat["cases"])]] != [
        r["id"] for r in chat["cases"]
    ]:
        raise ValueError("Chat run does not match the frozen case order or hash")
    report = {"holdout_sha256": digest, "holdout_size": len(cases), "paired_winner": None,
              "native": {"factory27": {"state": "not_run"}, "active27": {"state": "not_run"},
                         "v6_additive": {"state": "not_run"},
                         "qwen4": {"state": "memory_guard_before_load_completed", "attempts": [
                             qwen_attempt(args.data/"reports/v8"/report, args.data/"reports/v8"/log)
                             for report, log in (("qwen4.json", "window.log"),
                                                 ("qwen4-final.json", "window-final.log"))]}},
              "integrated_production_http": score_http(chat, {row["prefix"]: row for row in cases})}
    write_report(args.output, report)


if __name__ == "__main__":
    main()
