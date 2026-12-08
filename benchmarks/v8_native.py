"""Measure resident native 27B against the frozen V8 prompts."""
import argparse
from hashlib import sha256
from pathlib import Path

from benchmarks.v4_qwen4 import probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", required=True, choices=("factory27", "active27"))
    parser.add_argument("--case")
    args = parser.parse_args()
    args.max_tokens = 512
    args.verdict_first = False
    args.v5_trace = True
    index = (args.snapshot / "model.safetensors.index.json").read_bytes()
    config = (args.snapshot / "config.json").read_bytes()
    probe(args, {
        "repo": str(args.snapshot.resolve()),
        "revision": sha256(config + index).hexdigest(),
        "generation_complete": False,
    })


if __name__ == "__main__":
    main()
