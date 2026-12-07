"""Quantify SSD/VJP parity against unpartitioned differentiation in MLX."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

from model.delta_v3 import bounded_delta_vjp, recurrence
from model.stream_engine import ActivationStore, exact_layerwise
from model.train_reasoning_v3 import resume_step, save_step


def error(expected, actual, *, atol=1e-5, rtol=2e-5):
    if not mx.allclose(expected, actual, atol=atol, rtol=rtol).item():
        raise AssertionError(f"Parity error {mx.abs(expected - actual).max().item()}")
    return float(mx.abs(expected - actual).max().item())


def layerwise(directory):
    x = mx.random.normal((3, 5))
    weights = [(mx.random.normal((5, 5)) * .2, mx.random.normal((5,)) * .1) for _ in range(3)]
    mx.eval(x, weights)

    def block(index, parameters, state):
        weight, bias = parameters
        return state + mx.tanh(state @ weight + bias)

    def loss(state):
        return mx.mean(state**2)

    def resident(initial, *params):
        state = initial
        for index in range(len(weights)):
            state = block(index, params[index * 2:index * 2 + 2], state)
        return loss(state)

    target, expected = mx.vjp(resident, [x, *(value for pair in weights for value in pair)], [mx.array(1.0)])
    result = {}
    for preload in (False, True):
        store = ActivationStore(directory / f"forward-{preload}")
        observed, _, dx, grads = exact_layerwise(x, 3, weights.__getitem__, block, loss, store,
                                                 lambda _: None, prefetched=preload)
        previous = [value for index in range(3) for value in grads.read(index)]
        result[str(preload)] = {
            "loss_max_abs": error(target[0], observed[0]), "input_gradient_max_abs": error(expected[0], dx),
            "parameter_gradient_max_abs": max(error(a, b) for a, b in zip(expected[1:], previous, strict=True)),
        }
    return result


def delta(directory):
    config = TextModelArgs(hidden_size=32, intermediate_size=48, num_attention_heads=4, head_dim=8,
                           num_key_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                           linear_num_key_heads=2, linear_num_value_heads=4, rope_parameters=None)
    layer = DecoderLayer(config, 0)
    chosen = dict(tree_flatten(layer.parameters()))
    names = ["linear_attn.in_proj_qkv.weight", "mlp.down_proj.weight"]
    weights = [chosen[name] for name in names]
    hidden = mx.random.normal((1, 7, 32)) * .3
    conv = mx.random.normal((1, 3, 64)) * .2
    recurrent = mx.random.normal((1, 4, 8, 8)) * .2
    fn = recurrence(layer, names)
    joined = [hidden, conv, recurrent, *weights]
    outputs = fn(*joined)
    cotangents = [mx.random.normal(output.shape) * .1 for output in outputs]
    mx.eval(joined, cotangents)
    reference, reference_grads = mx.vjp(fn, joined, cotangents)
    report = {}
    for chunk in (1, 3, 4):
        actual, gradients = bounded_delta_vjp(fn, hidden, conv, recurrent, weights, cotangents, chunk,
                                              ActivationStore(directory / f"delta-{chunk}"), lambda _: None)
        report[str(chunk)] = {
            "outputs_y_conv_state": [error(a, b) for a, b in zip(reference, actual, strict=True)],
            "gradients_input_conv_state_weights": [error(a, b) for a, b in zip(reference_grads, gradients, strict=True)],
            "parameter_sgd_max_abs": max(error(p - 1e-2 * g, p - 1e-2 * h)
                                         for p, g, h in zip(weights, reference_grads[3:], gradients[3:], strict=True)),
        }
    return report


def optimizer_resume(directory):
    a = nn.Linear(6, 4)
    optim_a = optim.AdamW(learning_rate=3e-4)
    x = mx.random.normal((3, 6))
    y = mx.random.normal((3, 4))

    def update(model, optimizer, target):
        grad = nn.value_and_grad(model, lambda current: ((current(x) - target)**2).mean())
        loss, gradients = grad(model)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        return loss

    update(a, optim_a, y)
    path = directory / "optimizer.safetensors"
    identity = {"experiment": "deterministic_adamw_resume"}
    save_step(path, a, optim_a, {"update": 1, "identity": identity})
    b = nn.Linear(6, 4)
    optim_b = optim.AdamW(learning_rate=3e-4)
    assert resume_step(path, b, optim_b, identity) == 1
    expected = update(a, optim_a, y + .25)
    actual = update(b, optim_b, y + .25)
    expected_adam = dict(tree_flatten(optim_a.state))
    actual_adam = dict(tree_flatten(optim_b.state))
    assert expected_adam.keys() == actual_adam.keys()
    return {
        "second_step_loss_difference": error(expected, actual),
        "weights_difference": max(error(p, q) for (_, p), (_, q) in
                                  zip(tree_flatten(a.parameters()), tree_flatten(b.parameters()), strict=True)),
        "adamw_difference": max(error(expected_adam[key], actual_adam[key]) for key in expected_adam),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    mx.random.seed(12420)
    with TemporaryDirectory() as location:
        root = Path(location)
        result = {"device": str(mx.default_device()), "layerwise": layerwise(root), "native_delta": delta(root),
                  "optimizer_resume": optimizer_resume(root)}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
