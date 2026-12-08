"""Bounded full-chain gradient through native attention and recurrent 27B blocks."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_unflatten
from mlx_lm.tuner.lora import LoRALinear

from model.delta_v3 import bounded_delta_vjp, recurrence
from model.stream27 import load_tokenizer, log, open_checkpoint, step
from model.stream_engine import ActivationStore, HostBudget, atomic_json, spilled_prefix
from model.train27 import case_tokens, objective, snapshot
from model.train_reasoning_v3 import load_split


def configure(block, rank, mode):
    module = block.mlp if mode == "ffn" else (block.linear_attn if block.is_linear else block.self_attn)
    if mode == "ffn":
        names = ("up_proj", "down_proj")
    elif block.is_linear:
        names = ("in_proj_qkv", "in_proj_z")
    else:
        names = ("q_proj", "v_proj")
    for name in names:
        setattr(module, name, LoRALinear.from_base(getattr(module, name), r=rank, scale=rank / 2, dropout=0))
    return block


def zero_states(block, hidden):
    recurrent = block.linear_attn
    batch = hidden.shape[0]
    return (mx.zeros((batch, recurrent.conv_kernel_size - 1, recurrent.conv_dim), dtype=hidden.dtype),
            mx.zeros((batch, recurrent.num_v_heads, recurrent.head_v_dim, recurrent.head_k_dim), dtype=mx.float32))


def forward_chunks(block, hidden, limit):
    function = recurrence(block, ())
    convolution, state = zero_states(block, hidden)
    outputs = []
    for left in range(0, hidden.shape[1], limit):
        y, convolution, state = function(hidden[:, left:left + limit], convolution, state)
        mx.eval(y, convolution, state)
        outputs.append(y)
    return mx.concatenate(outputs, axis=1)


def forward_case(checkpoint, adapted, modes, indices, hidden, states, args, guard):
    states.write(indices[0], [hidden])
    for index in indices:
        guard.check(f"chain_forward_{index}")
        block = configure(checkpoint.block(index), args.rank, modes[index])
        block.update(tree_unflatten(adapted[index]))
        hidden = forward_chunks(block, hidden, args.chunk) if block.is_linear else step(block, hidden)
        states.write(index + 1, [hidden])
        del block
        mx.clear_cache()
    return hidden


def case_gradient(checkpoint, adapted, modes, indices, row, hidden, norm, head, directory, args, guard, loss=objective):
    boundary = ActivationStore(directory / "boundaries")
    final = forward_case(checkpoint, adapted, modes, indices, hidden, boundary, args, guard)
    value, directions = mx.vjp(lambda result: loss(head, norm, result, row), [final], [mx.array(1.0)])
    direction, = directions
    mx.eval(value, direction)
    del final
    store = ActivationStore(directory / "gradients")
    for index in reversed(indices):
        guard.check(f"chain_backward_{index}")
        block = configure(checkpoint.block(index), args.rank, modes[index])
        parameters = adapted[index]
        names = list(parameters)
        block.update(tree_unflatten(parameters))
        activation, = boundary.read(index)
        if block.is_linear:
            convolution, recurrent = zero_states(block, activation)
            temporal = ActivationStore(directory / f"temporal-{index}")
            y, gradients = bounded_delta_vjp(
                recurrence(block, names), activation, convolution, recurrent, list(parameters.values()),
                [direction, mx.zeros_like(convolution), mx.zeros_like(recurrent)], args.chunk, temporal, guard.check,
            )
            direction, _, _, *gradients = gradients
            del y, convolution, recurrent
            for path in temporal.root.glob("*.safetensors"):
                path.unlink()
        else:
            def forward(x, *params):
                block.update(tree_unflatten(list(zip(names, params, strict=True))))
                return step(block, x)
            _, partial = mx.vjp(forward, [activation, *parameters.values()], [direction])
            direction, *gradients = partial
            del partial
        mx.eval(direction, gradients)
        store.write(index, gradients)
        log(phase="native_backward", block=index, adaptation=modes[index], loss=value[0].item(),
            gradient_l2=mx.sqrt(sum((g.astype(mx.float32)**2).sum() for g in gradients)).item(),
            memory=guard.check(f"chain_gradient_materialized_{index}"))
        del block, gradients, activation
        mx.clear_cache()
    return value[0].item(), store


def run(args):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    guard = HostBudget(args.output)
    mx.random.seed(719239)
    checkpoint = open_checkpoint(args.model)
    tokenizer = load_tokenizer(checkpoint.root, {"trust_remote_code": False})
    train = load_split(args.data, "train")[:args.microsteps]
    dev = load_split(args.data, "dev")[:args.validation_docs]
    inputs = case_tokens(tokenizer, {"train": train, "dev": dev}, 384)
    inputs = [row for row in inputs if row["label"] or row["arm"] == "dev"]
    indices = list(range(64 - args.blocks, 64))
    modes = {index: ("attention" if index == 63 else "ffn") if args.mode == "mixed" else args.mode for index in indices}
    prefix = ActivationStore(args.prefix_directory or args.output / "prefix")
    hidden, disk = spilled_prefix(checkpoint, inputs, indices[0], prefix, guard, retained=(60,))
    norm, head = checkpoint.norm_and_head()
    initial = {}
    for index in indices:
        block = configure(checkpoint.block(index), args.rank, modes[index])
        initial[index] = snapshot(block)
        del block
    mx.clear_cache()
    original = {index: dict(values) for index, values in initial.items()}
    store = ActivationStore(args.output / "validation")

    def validate(adapters):
        pairs = {}
        for row, values in zip(inputs, hidden, strict=True):
            if row["arm"] == "dev":
                result = forward_case(checkpoint, adapters, modes, indices, values, store, args, guard)
                pairs.setdefault(row["id"], {})[row["label"]] = objective(head, norm, result, row).item()
        return pairs

    before = validate(initial)
    all_grads = []
    for i, (row, values) in enumerate(zip(inputs, hidden, strict=True)):
        if row["arm"] == "train":
            _, store_for_row = case_gradient(checkpoint, initial, modes, indices, row, values, norm, head,
                                             args.output / f"gradient-step-{i}", args, guard)
            all_grads.append(store_for_row)
    for index, parameters in initial.items():
        gradients = [store_for_row.read(index) for store_for_row in all_grads]
        mean = [sum(parts) / len(parts) for parts in zip(*gradients, strict=True)]
        magnitude = mx.sqrt(sum((g.astype(mx.float32)**2).sum() for g in mean)).item()
        if not math.isfinite(magnitude) or magnitude == 0:
            raise RuntimeError(f"No finite full-chain gradient for layer {index}")
        initial[index] = {key: p - args.rate * g / max(1.0, magnitude)
                          for (key, p), g in zip(parameters.items(), mean, strict=True)}
        mx.eval(initial[index])
    flat = {f"{index}.{key}": values for index, params in initial.items() for key, values in params.items()}
    adapter = args.output / "weights.safetensors"
    mx.save_safetensors(str(adapter), flat)
    after = validate(initial)
    restored = {index: {} for index in indices}
    for name, value in mx.load(str(adapter)).items():
        index, key = name.split(".", 1)
        restored[int(index)][key] = value
    if after != validate(restored):
        raise RuntimeError("Reloaded full-gradient checkpoint diverges")
    result = {
        "blocks": modes, "rank": args.rank, "chunk": args.chunk, "microsteps": len(all_grads),
        "validation_documents": len(dev),
        "parameters": sum(p.size for params in initial.values() for p in params.values()),
        "per_block_changed": {index: sum((value != original[index][key]).sum().item()
                                        for key, value in params.items()) for index, params in initial.items()},
        "sha256": sha256(adapter.read_bytes()).hexdigest(), "saved_and_reloaded": True,
        "memory": guard.check("chain_complete", health=True), "seconds": round(monotonic() - started, 2),
        "validation_before": before, "validation_after": after, "ssd": disk,
    }
    atomic_json(args.output / "result.json", result)
    log(phase="chain_complete", **result)
    if hasattr(checkpoint, "close"):
        checkpoint.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--blocks", type=int, choices=(2, 4, 8, 16, 64), default=2)
    cli.add_argument("--mode", choices=("attention", "ffn", "mixed"), default="mixed")
    cli.add_argument("--rank", type=int, choices=(8, 16, 32, 64), default=8)
    cli.add_argument("--chunk", type=int, choices=(1, 2, 4), default=4)
    cli.add_argument("--microsteps", type=int, choices=(1, 2, 4), default=1)
    cli.add_argument("--validation-docs", type=int, choices=(1, 2), default=2)
    cli.add_argument("--prefix-directory", type=Path)
    cli.add_argument("--rate", type=float, default=.01)
    run(cli.parse_args())
