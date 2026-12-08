"""Pair raw generations and terminal checks without guessing missing failure causes."""
from collections import Counter
import json
from pathlib import Path
import sys
import re
import unicodedata


def identify_reason(check):
    if not check or not check.get("invalid"):
        return "UNKNOWN_REJECTION"
    verdict = check.get("checks", {})
    reason = check.get("result", {}).get("invalid_reason")
    if reason == "json":
        return "INVALID_RESPONSE_FORMAT"
    if reason == "unverified quotation in answer":
        return "CITATION_NOT_FOUND"
    if reason == "quote index":
        return "CITATION_INVALID_RANGE_INDEX"
    if verdict.get("completed") is False:
        return "INCOMPLETE_ANSWER"
    if verdict.get("appeal_edition") is False:
        return "TEMPORAL_LAW_MISMATCH"
    if verdict.get("supported_numeric_references") is False:
        return "UNSUPPORTED_LEGAL_CLAIM"
    if verdict.get("language_identity") is False:
        return "LANGUAGE_OR_IDENTITY_FILTER"
    return "UNKNOWN_REJECTION"


RUS = frozenset("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя")


def details(attempt):
    check = attempt.get("checks", {})
    result = check.get("result") or {}
    text = result.get("answer", "")
    if check.get("checks", {}).get("language_identity") is False:
        letters = sorted({char for char in text if char.isalpha() and char not in RUS})
        return {"non_russian_letters": [{"char": char, "codepoint": f"U+{ord(char):04X}",
                                         "name": unicodedata.name(char, "UNKNOWN")} for char in letters],
                "number_marker": bool(re.search(r"\bN\s*[0-9]", text))}
    return {}


def main(trace, report):
    runs = {}
    for line in trace.read_text().splitlines():
        event = json.loads(line)
        case = runs.setdefault(event["case"], {})
        case.setdefault(event["attempt"], {})[event["phase"]] = event
    output = []
    for case, attempts in runs.items():
        terminal = attempts[max(attempts)]
        final = terminal.get("final", {}).get("result")
        failed = None if final is None else bool(final.get("rejected"))
        output.append({"case": case, "attempts": len(attempts), "terminal_observed": final is not None,
                       "failed": failed, "first_failed_check": identify_reason(attempts[min(attempts)].get("checks"))
                       if len(attempts) > 1 else None,
                       "last_failed_check": identify_reason(terminal.get("checks")) if failed else None,
                       "native_reasons": [attempt.get("checks", {}).get("result", {}).get("invalid_reason")
                                          for attempt in attempts.values()],
                       "attempt_details": [details(a) for a in attempts.values()],
                       "response": final.get("answer") if final else None})
    counts = Counter(row["last_failed_check"] for row in output if row["failed"])
    report.write_text(json.dumps({"completed": sum(x["terminal_observed"] for x in output),
                                  "rejected": sum(counts.values()), "reported_reasons": counts,
                                  "cases": output, "blind_legal_grades": None},
                                 ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
