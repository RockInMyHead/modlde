"""Verify the effect of the saved residual on full-vocabulary prompt logits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mlx.core as mx

from model.reasoning_v3 import LegalReasoningBlock
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json, pinned_inputs
from model.train27 import case_tokens
from model.train_reasoning_v3 import load_split


def run(args):
    guard = HostBudget(args.output.parent)
    checkpoint = open_checkpoint(args.model)
    stored = json.loads((args.adapter / "training.json").read_text())
    assert stored["identity"]["model"] == checkpoint.fingerprint
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    splits = {part: load_split(args.data, part) for part in ("train", "dev")}
    inputs = case_tokens(tokenizer, splits, 384)
    store = ActivationStore(args.adapter / "train-ssd")
    progress = json.loads((store.root / "progress.json").read_text())
    assert progress["identity"] == pinned_inputs(inputs, checkpoint.fingerprint)
    index = min((i for i, row in enumerate(inputs) if row["arm"] == "dev" and row["label"]),
                key=lambda i: inputs[i]["id"])
    row = inputs[index]
    # A causal suffix position before the first answer token, from the frozen prefix.
    prefix = store.read(63)[index][:, :row["first"] + 1]
    guard.check("logit_probe", health=True)
    block = checkpoint.block(63)
    norm, output = checkpoint.norm_and_head()
    reasoning = LegalReasoningBlock(checkpoint.args.hidden_size, stored["identity"]["width"],
                                    stored["identity"]["iterations"])
    path = args.adapter / "reasoning" / "weights.safetensors"
    assert sha256(path.read_bytes()).hexdigest() == stored["reasoning"]["sha256"]
    reasoning.load_weights(str(path))

    def logits(states):
        return output(norm(step(block, states)[:, -1]))[0].astype(mx.float32)

    reference = logits(prefix)
    adapted = logits(reasoning(prefix))
    reasoning.up.weight = mx.zeros_like(reasoning.up.weight)
    disabled = logits(reasoning(prefix))
    mx.eval(reference, adapted, disabled)
    assert mx.array_equal(reference.view(mx.uint32), disabled.view(mx.uint32)).item()
    baseline_logprob = reference - mx.logsumexp(reference)
    candidate_logprob = adapted - mx.logsumexp(adapted)
    tokens = [mx.argmax(array).item() for array in (reference, adapted, disabled)]
    result = {"dev_doc": row["id"], "vocabulary": reference.size, "prefix_tokens": prefix.shape[1],
              "gate_disabled_identical_logit_bits": True,
              "max_absolute_delta_enabled": mx.abs(reference - adapted).max().item(),
              "kl_base_to_candidate": (mx.exp(baseline_logprob) * (baseline_logprob - candidate_logprob)).sum().item(),
              "greedy_ids_base_enabled_disabled": tokens,
              "greedy_strings_base_enabled_disabled": [tokenizer.decode([token]) for token in tokens],
              "memory": guard.check("logit_probe_complete", health=True)}
    atomic_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "adapter", "data", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
