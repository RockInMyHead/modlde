"""Reproduce the original V2 temporal regression with per-document losses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

from benchmarks.transfer27 import cases
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json, spilled_prefix
from model.train27 import attach, case_tokens, statistics
from model.train_reasoning_v3 import group_rows, paired, selection


def run(args):
    guard = HostBudget(args.output.parent)
    checkpoint = open_checkpoint(args.model)
    point = json.loads((args.adapter / "result.json").read_text())
    weights = args.adapter / "adapters.safetensors"
    assert point["actual_base"]["configuration_and_index_sha256"] == checkpoint.fingerprint
    assert sha256(weights.read_bytes()).hexdigest() == point["checkpoint_sha256"]
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    dates = [row for row in cases(args.old, args.expanded) if row["category"] == "original_commencement"]
    inputs = case_tokens(tokenizer, {"old_test": dates}, 512)
    states, _ = spilled_prefix(checkpoint, inputs, 63, ActivationStore(args.scratch), guard)
    examples = group_rows(inputs, states)
    native = checkpoint.block(63)
    norm, head = checkpoint.norm_and_head()
    before = selection(lambda values: step(native, values), head, norm, examples, guard, "replay_before")
    config = json.loads((args.adapter / "adapter_config.json").read_text())
    candidate = attach(native, config["lora_parameters"])
    prefix = "language_model.model.layers.63."
    candidate.update(tree_unflatten([(key.removeprefix(prefix), value) for key, value in mx.load(str(weights)).items()]))
    after = selection(lambda values: step(candidate, values), head, norm, examples, guard, "replay_after")
    result = {"baseline": statistics(before), "v2": statistics(after), "paired": paired(before, after),
              "items": dates, "nll": {"baseline": before, "v2": after}, "memory": guard.check("replay_done", health=True)}
    atomic_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key not in ("items", "nll")}, ensure_ascii=False))
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "adapter", "old", "expanded", "scratch", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
