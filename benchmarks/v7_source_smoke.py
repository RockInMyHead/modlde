"""Check identity and gradient flow using a saved native 27B activation."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from model.prefix_v6 import read_activation
from model.source_reasoning_v7 import SourceReasoningV7
from model.stream27 import load_tokenizer
from model.training_v4 import source_span
from model.v4_prompts import prompt_tokens


def run():
    row = json.loads(Path("data-v6/source-swap.jsonl").read_text().splitlines()[0])
    tok = load_tokenizer(Path("model-meta").resolve(), {"trust_remote_code": False})
    prompt = prompt_tokens(tok, row)
    span = source_span(tok, row, prompt)
    x = read_activation(Path("checkpoints/v6-source-swap-eval/prefix/63/0000.safetensors"), 0)
    first = x.shape[1] - 1
    result = []
    for fixed in (False, True):
        mx.random.seed(42)
        net = SourceReasoningV7(x.shape[-1], fixed_input=fixed)
        assert mx.array_equal(x, net(x, span, first)).item()
        assert mx.array_equal(x, net(x, None, first)).item()

        def loss():
            return mx.mean(net(x, span, first)[:, -1].astype(mx.float32))

        grad = nn.value_and_grad(net, loss)
        _, initial = grad()
        optim.SGD(learning_rate=.05).update(net, initial)
        mx.eval(net.parameters())
        _, updated = grad()
        keys = ("output", "query", "key", "value")
        before = {k: mx.linalg.norm(initial[k]["weight"]).item() for k in keys}
        after = {k: mx.linalg.norm(updated[k]["weight"]).item() for k in keys}
        assert before["output"] > 0 and all(v > 0 for v in after.values())
        result.append({"fixed_input": fixed, "initial": before, "after_one_local_update": after})
    return {"scope": "Local gradient smoke on known V6 activations, no language-model training", "checks": result}


if __name__ == "__main__":
    result = run()
    Path("reports/v7-source-smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
