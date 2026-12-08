"""Measure the integrated chat on frozen public court documents."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen
from uuid import uuid4

from benchmarks.v4_qwen4 import write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.cases.read_bytes()
    report = {"holdout_sha256": sha256(data).hexdigest(),
              "mode": "integrated_production_http", "cases": [], "state": "running"}
    write_report(args.output, report)
    for row in json.loads(data)["cases"]:
        payload = {"question": row["question"], "document": row["document"], "limit": 512, "think": False,
                   "history": [], "auto_web": False}
        request = Request("http://127.0.0.1:8768/chat",
                          data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json", "X-Vindex-Session": str(uuid4())})
        start = monotonic()
        try:
            with urlopen(request, timeout=90) as response:
                result = json.load(response)
            answer = result.get("answer", result.get("text", ""))
            case = {"result": result, "literal_requested_quote": row["quote"] in answer}
        except (OSError, ValueError) as error:
            case = {"error": str(error)}
        report["cases"].append({"id": row["prefix"], "wall_seconds": monotonic()-start, **case})
        write_report(args.output, report)
    report["state"] = "complete"
    write_report(args.output, report)


if __name__ == "__main__":
    main()
