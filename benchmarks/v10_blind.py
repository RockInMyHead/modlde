"""Pack raw candidates with opaque labels; keep unblinding material separate."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def main(trace, sources, output, key):
    cases = {row["prefix"]: row for row in json.loads(sources.read_bytes())["cases"]}
    by_case = {}
    mapping = {}
    for line in trace.read_text().splitlines():
        event = json.loads(line)
        if event["phase"] != "raw":
            continue
        case, attempt = event["case"], event["attempt"]
        identity = sha256(f"v10-assessor:{case}:{attempt}".encode()).hexdigest()[:14]
        mapping[identity] = {"case": case, "attempt": attempt}
        by_case.setdefault(case, []).append({"candidate": identity, "answer": event["raw"]})
    packet = [{**{name: cases[case][name] for name in ("document", "question", "criteria")},
               "candidates": sorted(candidates, key=lambda it: it["candidate"])}
              for case, candidates in sorted(by_case.items())]
    output.write_text(json.dumps(packet, ensure_ascii=False, indent=2)+"\n")
    key.write_text(json.dumps(mapping, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
