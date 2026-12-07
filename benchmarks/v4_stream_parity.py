"""Measure multi-example native hybrid MLX training and checkpoint parity."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

from model.stream27 import step
from model.stream_engine import ActivationStore, HostBudget, accumulated_layerwise, atomic_json
from model.train_reasoning_v3 import resume_step, save_step


class Parameters(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.stages = [{f"w{i}": value for i, (_, value) in enumerate(tree_flatten(b.parameters()))}
                       for b in blocks]


def data(config):
    sizes = 5, 9, 7
    return [(mx.random.normal((1, size, config.hidden_size)) * .2,
             mx.random.normal((1, size, config.hidden_size)) * .1)
            for size in sizes]


def compare(actual, reference, tolerance):
    if actual.keys() != reference.keys():
        raise AssertionError("Parameter layouts differ")
    worst = max(mx.abs(actual[name] - reference[name]).max().item() for name in actual)
    if worst > tolerance:
        raise AssertionError(f"Maximum difference {worst} exceeds {tolerance}")
    return worst


def check(root, mixed, guard):
    mx.random.seed(98122)
    config = TextModelArgs(hidden_size=32, intermediate_size=48, num_attention_heads=4, head_dim=8,
                           num_key_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                           linear_num_key_heads=2, linear_num_value_heads=4, rope_parameters=None)
    blocks = [DecoderLayer(config, i) for i in range(4)]
    names = [[name for name, _ in tree_flatten(block.parameters())] for block in blocks]
    a, b = Parameters(blocks), Parameters(blocks)
    optim_a, optim_b = [optim.AdamW(learning_rate=3e-4, weight_decay=.01) for _ in range(2)]
    samples = data(config)
    token_count = sum(x.size for x, _ in samples)
    dtype = mx.bfloat16 if mixed else mx.float32
    tolerance = 0.00006 if mixed else 0.000002
    # Near-zero gradients can diverge slightly after division by AdamW's epsilon.
    update_tolerance = 0.00006 if mixed else 0.00001

    def apply(index, weights, hidden):
        model = blocks[index]
        model.update(tree_unflatten([(name, weight.astype(dtype)) for name, weight in zip(
            names[index], weights, strict=True)]))
        return step(model, hidden)

    def cost(target):
        return lambda output: mx.sum((output.astype(mx.float32) - target)**2) / token_count

    def stage_parameters(container, index):
        weights = container.stages[index]
        return [weights[f"w{i}"] for i in range(len(names[index]))]

    def reference(model, batch):
        contributions = []
        for x, y in batch:
            state = x.astype(dtype)
            for index in range(len(blocks)):
                state = apply(index, stage_parameters(model, index), state)
            contributions.append(cost(y)(state))
        return sum(contributions)

    def update(path, batch, resident, streamed, adam_reference, adam_streamed):
        ref_loss, ref_grad = nn.value_and_grad(resident, reference)(resident, batch)
        loads = []

        def load(index):
            parameters = stage_parameters(streamed, index)
            loads.append((index, sum(param.nbytes for param in parameters)))
            return parameters

        hidden, targets = zip(*batch, strict=True)
        values, _, gradients, telemetry = accumulated_layerwise(
            [x.astype(dtype) for x in hidden], len(blocks), load, apply, [cost(y) for y in targets],
            ActivationStore(path), guard,
        )
        observed = {"stages": [{f"w{i}": g for i, g in enumerate(gradients.read(index))}
                               for index in range(len(blocks))]}
        telemetry["observed_gradient_read_bytes"] = sum(gradients.file(i).stat().st_size for i in range(len(blocks)))
        order = [index for index, _ in loads]
        assert order == [0, 1, 2, 3, 3, 2, 1, 0]
        telemetry["stage_weight_bytes"] = sum(size for _, size in loads)
        telemetry["stage_reads"] = order
        loss_error = abs(sum(values).item() - ref_loss.item())
        if loss_error > tolerance:
            raise AssertionError(f"Loss difference {loss_error} exceeds {tolerance}")
        gradient_error = compare(dict(tree_flatten(observed)), dict(tree_flatten(ref_grad)), tolerance)
        before = monotonic()
        adam_reference.update(resident, ref_grad)
        adam_streamed.update(streamed, observed)
        mx.eval(resident.parameters(), streamed.parameters(), adam_reference.state, adam_streamed.state)
        telemetry["two_optimizer_seconds"] = monotonic() - before
        telemetry["input_tokens"] = sum(x.shape[1] for x in hidden)
        telemetry["tokens_per_streaming_second"] = telemetry["input_tokens"] / (
            telemetry["forward_seconds"] + telemetry["backward_seconds"])
        return telemetry | {"loss_max_abs": loss_error, "gradient_max_abs": gradient_error,
            "weight_max_abs": compare(dict(tree_flatten(resident.parameters())),
                                      dict(tree_flatten(streamed.parameters())), update_tolerance),
            "adamw_max_abs": compare(dict(tree_flatten(adam_reference.state)),
                                     dict(tree_flatten(adam_streamed.state)), tolerance)}

    first = update(root / "first", samples, a, b, optim_a, optim_b)
    path = root / "resume.safetensors"
    identity = {"experiment": "v4_hybrid", "mixed": mixed}
    save_step(path, b, optim_b, {"update": 1, "identity": identity})
    restored, opt = Parameters(blocks), optim.AdamW(learning_rate=3e-4, weight_decay=.01)
    assert resume_step(path, restored, opt, identity) == 1
    assert resume_step(path, a, optim_a, identity) == 1
    changed = [(x, y + .02) for x, y in samples]
    second = update(root / "second", changed, a, restored, optim_a, opt)
    expected, expected_opt = Parameters(blocks), optim.AdamW(learning_rate=3e-4, weight_decay=.01)
    assert resume_step(path, expected, expected_opt, identity) == 1
    uninterrupted = update(root / "uninterrupted", changed, expected, b, expected_opt, optim_b)
    return {"mixed_bfloat16_fp32_master": mixed, "gradient_tolerance": tolerance,
            "update_tolerance": update_tolerance, "delta_layers": 3, "attention_layers": 1,
            "microbatches": len(samples), "first_update": first, "resumed_update": second,
            "uninterrupted_update": uninterrupted,
            "resume_weight_max_abs": compare(dict(tree_flatten(b.parameters())),
                                             dict(tree_flatten(restored.parameters())), 0.),
            "resume_optimizer_max_abs": compare(dict(tree_flatten(optim_b.state)),
                                                dict(tree_flatten(opt.state)), 0.)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    host = HostBudget(args.output.parent)

    def guard(phase):
        host.check(phase, health=False)

    with TemporaryDirectory() as location:
        root = Path(location)
        result = {"device": str(mx.default_device()),
                  "runs": [check(root / str(mixed), mixed, guard) for mixed in (False, True)],
                  "memory": host.check("v4_hybrid_parity", health=True)}
    atomic_json(args.output, result)
