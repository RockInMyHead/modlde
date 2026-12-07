"""SSD-backed activation storage and layerwise vector-Jacobian products."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import shutil
from time import monotonic

import mlx.core as mx
import numpy as np

from model.stream27 import MIB, ModelParts, StudioBudget, log, step, tensor_array


class HostBudget(StudioBudget):
    """Keep the original macOS and MLX gates, and bound process RSS and scratch."""

    def __init__(self, path, budget=3072, growth=128, rss_mib=5120):
        self.path = Path(path)
        self.rss_mib = rss_mib
        super().__init__(budget, growth)

    def check(self, phase, health=False):
        result = super().check(phase, health)
        result["process_peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MIB, 2)
        result["scratch_free_mib"] = shutil.disk_usage(self.path).free // MIB
        if result["process_peak_rss_mib"] > self.rss_mib or result["scratch_free_mib"] < 1024:
            log(phase="guard_stop", **result)
            raise RuntimeError("Experiment stopped by process RSS or scratch capacity guard")
        # Clear the growing pool between blocks, including the CPU-backed reader.
        return result


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


class ActivationStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def file(self, index):
        return self.root / f"{index:04d}.safetensors"

    def write(self, index, values):
        mx.eval(values)
        path = self.file(index)
        temporary = path.with_suffix(".tmp.safetensors")
        mx.save_safetensors(str(temporary), {str(i): value for i, value in enumerate(values)})
        os.replace(temporary, path)
        return path.stat().st_size

    def read(self, index):
        arrays = mx.load(str(self.file(index)))
        return [arrays[str(i)] for i in range(len(arrays))]


def pinned_inputs(prefix_inputs, fingerprint):
    encoded = json.dumps([fingerprint, [item["tokens"] for item in prefix_inputs]], separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def spilled_prefix(checkpoint, rows, layers, store, guard, retained=()):
    """Commit each native layer boundary before reclaiming the previous snapshot."""
    manifest_path = store.root / "progress.json"
    identity = pinned_inputs(rows, checkpoint.fingerprint)
    if manifest_path.exists():
        progress = json.loads(manifest_path.read_text())
        if progress["identity"] != identity or not 0 <= progress["boundary"] <= 63:
            raise ValueError("Activation scratch does not belong to these exact model inputs")
        if store.file(progress["boundary"]).stat().st_size != progress["bytes"]:
            raise ValueError("Incomplete activation checkpoint")
        if progress["boundary"] > layers:
            if store.file(layers).stat().st_size != progress["bytes"]:
                raise ValueError("Incomplete retained activation checkpoint")
            return store.read(layers), progress | {"read_retained_boundary": layers}
    else:
        token_array, representations = checkpoint.embedding_table([t for row in rows for t in row["tokens"]])
        values = [representations[mx.array(np.searchsorted(token_array, row["tokens"]))][None] for row in rows]
        progress = {"identity": identity, "boundary": 0, "bytes": store.write(0, values), "total_written": 0}
        atomic_json(manifest_path, progress)
        del token_array, representations, values
    log(phase="prefix_resume", boundary=progress["boundary"], bytes=progress["bytes"])
    started = monotonic()
    for index in range(progress["boundary"], layers):
        guard.check(f"before_layer_{index}", health=index % 8 == 0)
        hidden = store.read(index)
        block = checkpoint.block(index)
        next_hidden = []
        for values in hidden:
            output = step(block, values)
            mx.eval(output)
            next_hidden.append(output)
        size = store.write(index + 1, next_hidden)
        del block, hidden, next_hidden, output, values
        mx.clear_cache()
        progress.update(boundary=index + 1, bytes=size, total_written=progress["total_written"] + size)
        atomic_json(manifest_path, progress)
        if index not in retained:
            store.file(index).unlink(missing_ok=True)
        memory = guard.check(f"after_layer_{index}")
        if index % 8 == 0 or index + 1 == layers:
            log(phase="prefix", layer=index, seconds=round(monotonic() - started, 2), memory=memory, **progress)
    return store.read(layers), progress


@contextmanager
def staged_layers(indices, loader, prefetched=False):
    """One current stage and at most one next stage, with a single I/O worker."""
    def serial():
        for i in indices:
            yield i, loader(i)

    def overlap(pool):
        remaining = iter(indices)
        current = next(remaining, None)
        if current is None:
            return
        future = pool.submit(loader, current)
        for successor in remaining:
            layer = future.result()
            future = pool.submit(loader, successor)
            yield current, layer
            current = successor
        yield current, future.result()

    if prefetched:
        with ThreadPoolExecutor(max_workers=1) as pool:
            yield overlap(pool)
    else:
        yield serial()


class StagedNativeBlock(ModelParts):
    """Build a native block from one immutable host-side I/O buffer."""

    def __init__(self, checkpoint, index, entries):
        self.args = checkpoint.args
        self.quant = checkpoint.quant
        self.groups = {index: checkpoint.groups[index]}
        self.entries = entries

    def tensor(self, name, rows=None):
        if rows is not None:
            raise ValueError("Block buffers only contain complete tensors")
        return tensor_array(*self.entries[name])


def fetch_native_block(checkpoint, index, max_bytes=256 * MIB):
    keys = checkpoint.groups[index]
    required = sum(checkpoint.table[key][-1] for key in keys)
    if required > max_bytes:
        raise ValueError(f"Native layer {index} exceeds the explicit staging budget")
    return StagedNativeBlock(checkpoint, index, {key: checkpoint.read_raw(key) for key in keys})


def exact_layerwise(initial, count, loader, function, output_loss, store, guard, prefetched=False):
    """Recompute every stage and pass its input cotangent in reverse order.

    Loader returns the explicit per-stage parameters. Function accepts the
    parameter list and stage input. Gradients are written separately from
    activation buffers and can be consumed one layer at a time by an optimizer.
    """
    store.write(0, [initial])
    with staged_layers(range(count), loader, prefetched) as stages:
        for index, parameters in stages:
            guard(f"forward_{index}")
            state = function(index, parameters, store.read(index)[0])
            store.write(index + 1, [state])
            del parameters, state
    final = store.read(count)[0]
    loss, derivatives = mx.vjp(output_loss, [final], [mx.array(1.0, dtype=final.dtype)])
    direction, = derivatives
    mx.eval(loss, direction)
    gradients = ActivationStore(store.root / "gradients")
    with staged_layers(range(count - 1, -1, -1), loader, prefetched) as stages:
        for index, parameters in stages:
            guard(f"backward_{index}")
            activation, = store.read(index)
            def forward(x, *weights):
                return function(index, weights, x)
            _, partial = mx.vjp(forward, [activation, *parameters], [direction])
            direction, *local = partial
            mx.eval(direction, local)
            gradients.write(index, local)
            del activation, parameters, local, partial
    return loss, final, direction, gradients


def accumulated_layerwise(initial, count, loader, function, losses, store, guard):
    """Reuse each staged layer for all examples in both directions.

    Each loss must return a sum in float32. The caller chooses its common
    normalization so that differently sized microbatches are weighted correctly.
    """
    telemetry = {"ssd_write_bytes": store.write(0, initial), "ssd_read_bytes": 0}
    started = monotonic()
    with staged_layers(range(count), loader, prefetched=True) as stages:
        for index, parameters in stages:
            guard(f"multi_forward_{index}")
            states = store.read(index)
            telemetry["ssd_read_bytes"] += store.file(index).stat().st_size
            outputs = [function(index, parameters, state) for state in states]
            telemetry["ssd_write_bytes"] += store.write(index + 1, outputs)
            del parameters, states, outputs
    telemetry["forward_seconds"] = monotonic() - started
    started = monotonic()
    output = store.read(count)
    telemetry["ssd_read_bytes"] += store.file(count).stat().st_size
    evaluated = [mx.vjp(loss, [state], [mx.array(1., dtype=mx.float32)])
                 for state, loss in zip(output, losses, strict=True)]
    values = [value[0] for value, _ in evaluated]
    cotangents = [gradient[0] for _, gradient in evaluated]
    mx.eval(values, cotangents)
    del output, evaluated
    gradients = ActivationStore(store.root / "shared-gradients")
    with staged_layers(range(count - 1, -1, -1), loader, prefetched=True) as stages:
        for index, parameters in stages:
            guard(f"multi_backward_{index}")
            states = store.read(index)
            telemetry["ssd_read_bytes"] += store.file(index).stat().st_size

            def forward(x, *weights):
                return function(index, weights, x)

            def parameter_gradients():
                for position, (state, cotangent) in enumerate(zip(states, cotangents, strict=True)):
                    _, partial = mx.vjp(forward, [state, *parameters], [cotangent])
                    cotangents[position] = partial[0]
                    yield [part.astype(mx.float32) for part in partial[1:]]

            parts = parameter_gradients()
            sums = next(parts)
            mx.eval(sums, cotangents[0])
            for local in parts:
                sums = [previous + new for previous, new in zip(sums, local, strict=True)]
                mx.eval(sums, cotangents)
            telemetry["ssd_write_bytes"] += gradients.write(index, sums)
            del parameters, states, parts, sums
    telemetry["backward_seconds"] = monotonic() - started
    return values, cotangents, gradients, telemetry
