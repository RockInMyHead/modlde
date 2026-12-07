"""Check bounded asynchronous staging on actual 27B blocks."""
import argparse
from pathlib import Path
from statistics import median
from time import monotonic

import mlx.core as mx

from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json, fetch_native_block, staged_layers
from model.train27 import prompt_tokens
from model.train_reasoning_v3 import load_split


def run(args):
    guard = HostBudget(args.output.parent)
    point = open_checkpoint(args.model)
    tokenizer = load_tokenizer(point.root, {"trust_remote_code": False})
    row = min(load_split(args.data, "dev"), key=lambda item: item["id"])
    state = point.embedding(prompt_tokens(tokenizer, row))
    result = {"serial": [], "double_buffered": []}
    expected = None
    for prefetch in (False, True, True, False):
        label = "double_buffered" if prefetch else "serial"
        begin = monotonic()
        hidden = state
        with staged_layers(range(4), lambda index: fetch_native_block(point, index), prefetch) as buffered:
            for index, stage in buffered:
                guard.check("prefetch_before_materialize")
                block = stage.block(index)
                hidden = step(block, hidden)
                mx.eval(hidden)
                del block, stage
                mx.clear_cache()
        duration = monotonic() - begin
        result[label].append(duration)
        if expected is None:
            expected = hidden
        elif not mx.array_equal(expected, hidden).item():
            raise RuntimeError("The prefetched native block path changed outputs")
    report = {"layers": [0, 1, 2, 3], "same_activation_bits": True, "maximum_buffer_mib": 256,
              "number_of_buffers": 2, "seconds": result, "median_seconds": {k: median(v) for k, v in result.items()},
              "memory": guard.check("prefetch_done", health=True)}
    atomic_json(args.output, report)
    print(report)
    if hasattr(point, "close"):
        point.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
