"""Matched V7 pilot with native 27B SFT and a same-prompt source-memory swap."""
import json
from hashlib import sha256
from pathlib import Path
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from model.prefix_v6 import ShardedPrefix
from model.source_reasoning_v7 import SourceReasoningV7
from model.stream27 import load_tokenizer, open_checkpoint, step
from model.stream_engine import HostBudget, atomic_json
from model.train27 import snapshot
from model.train_v6 import contrasts, load_rows, sft_loss, targets
from model.training_v4 import source_span
from model.v4_prompts import prompt_tokens


def main():
    data = Path("data-v5/strategy-balanced")
    manifest = json.loads(Path("reports/v5-strategy-balanced.json").read_text())
    output = Path("checkpoints/v7-native-pilot")
    output.mkdir(parents=True, exist_ok=True)
    guard = HostBudget(output)
    checkpoint = open_checkpoint(Path("model-meta"))
    try:
        tok = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
        train = load_rows(data, manifest, "train", "s2")
        before_replay = [*targets(tok, train), *targets(tok, load_rows(data, manifest, "dev", "s2")),
                         *contrasts(tok, load_rows(data, manifest, "dev", "s3"))]
        replay = [r | {"record_id": r["id"]} for line in Path("data-v4/train.jsonl").read_text().splitlines()
                  if (r := json.loads(line))["category"] == "general_replay"]
        ssd = ShardedPrefix(Path("checkpoints/v6-d1-s2/prefix"), before_replay + targets(tok, replay), checkpoint.fingerprint)
        swaps = [json.loads(line) for line in Path("data-v6/source-swap.jsonl").read_text().splitlines()]
        prepared = contrasts(tok, swaps)
        held = ShardedPrefix(Path("checkpoints/v6-source-swap-eval/prefix"), prepared, checkpoint.fingerprint)
        def span(row):
            return source_span(tok, row, prompt_tokens(tok, row))
        selected = sorted(random.Random(7).sample(range(len(train)), 8))
        frozen = checkpoint.block(63)
        norm, head = checkpoint.norm_and_head()
        published = {}
        for fixed in (False, True):
            mx.random.seed(42)
            model = SourceReasoningV7(checkpoint.args.hidden_size, fixed_input=fixed)
            optimizer = optim.AdamW(learning_rate=3e-4)
            losses = []
            for index in selected * 2:
                guard.check("v7_update")
                row = before_replay[index]
                states = ssd.read(index)
                bounds = span(train[index])
                first = row["first"]
                def forward(x):
                    return step(frozen, model(x, bounds, first))
                grad = nn.value_and_grad(model, sft_loss(forward, head, norm))
                loss, gradient = grad(model, row, states)
                optimizer.update(model, gradient)
                mx.eval(model.parameters(), optimizer.state, loss)
                losses.append(loss.item() / len(row["labels"]))
            path = output / ("fixed.safetensors" if fixed else "recurrent.safetensors")
            weights = snapshot(model)
            mx.save_safetensors(str(path), weights)
            restored = mx.load(str(path))
            assert all(mx.array_equal(value, restored[key]).item() for key, value in weights.items())
            digest = sha256(path.read_bytes()).hexdigest()
            name = "source-v7-fixed" if fixed else "source-v7"
            arm = output / name
            arm.mkdir(exist_ok=True)
            link = arm / "weights.safetensors"
            if not link.exists():
                link.symlink_to(Path("..") / path.name)
            if link.resolve() != path.resolve():
                raise ValueError(f"{name} points to a different checkpoint")
            published[name] = {"selected_sha256": digest}
            margins = []
            for i, row in enumerate(prepared):
                states = held.read(i)
                other = i ^ 1
                assert row["family"] == prepared[other]["family"]
                first = states.shape[1] - 1
                modes = [model.source(states, span(swaps[i])), model.source(held.read(other), span(swaps[other])), None]
                scores = []
                for evidence in modes:
                    h = step(frozen, model.read(states, evidence, first))[:, -1]
                    v = head(norm(h))[0, mx.array([row["chosen"], row["rejected"]])].astype(mx.float32)
                    scores.append((v[0] - v[1]).item())
                margins.append(dict(family=row["family"], native=scores[0], swapped=scores[1], off=scores[2]))
            atomic_json(Path("reports") / f"v7-native-{path.stem}.json",
                        {"scope": "D1 SFT pilot, known V6 swap diagnostic", "base": checkpoint.fingerprint,
                         "train_indices": selected, "weight_sha256": digest,
                         "tokens": 2 * sum(len(before_replay[i]["labels"]) for i in selected),
                         "losses": losses, "margins": margins})
        atomic_json(output / "result.json", {"recipe": {"model": checkpoint.fingerprint, "source_width": 128,
                                                         "source_passes": 2}, "arms": published})
    finally:
        checkpoint.close()


if __name__ == "__main__":
    main()
