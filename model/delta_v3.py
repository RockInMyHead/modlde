"""Recompute the native unpadded DeltaNet recurrence in small BPTT windows."""
import mlx.core as mx
from mlx.utils import tree_unflatten
from mlx_lm.models.cache import ArraysCache


def recurrence(layer, names):
    """Expose the native decoder block and both recurrent states as pure I/O."""
    layer.train()

    def run(hidden, convolution, recurrent, *parameters):
        if names:
            layer.update(tree_unflatten(list(zip(names, parameters, strict=True))))
        cache = ArraysCache(size=2)
        cache[0], cache[1] = convolution, recurrent
        output = layer(hidden, mask=None, cache=cache)
        return [output, cache[0], cache[1]]

    return run


def bounded_delta_vjp(function, hidden, convolution, recurrent, parameters, cotangents, chunk, store, guard):
    """Return activation and parameter VJPs while preserving cross-window adjoints."""
    if not 1 <= chunk <= hidden.shape[1]:
        raise ValueError("Chunk must fit the unpadded input")
    forward_outputs = []
    total = hidden.shape[1]
    for left in range(0, total, chunk):
        guard("delta_forward_preflight")
        store.write(left, [convolution, recurrent])
        output, convolution, recurrent = function(hidden[:, left:left + chunk], convolution, recurrent, *parameters)
        mx.eval(output, convolution, recurrent)
        forward_outputs.append(output)
        guard("delta_forward_materialized")
    dy, d_conv, d_rec = cotangents
    reversed_dx = []
    accumulated = [mx.zeros_like(p) for p in parameters]
    for left in reversed(range(0, total, chunk)):
        guard("delta_recompute_preflight")
        old_conv, old_rec = store.read(left)
        right = left + chunk
        _, local = mx.vjp(function, [hidden[:, left:right], old_conv, old_rec, *parameters],
                          [dy[:, left:right], d_conv, d_rec])
        dx, d_conv, d_rec, *dp = local
        reversed_dx.append(dx)
        accumulated = [left_value + right_value for left_value, right_value in zip(accumulated, dp, strict=True)]
        mx.eval(dx, d_conv, d_rec, accumulated)
        guard("delta_recompute_materialized")
    y = mx.concatenate(forward_outputs, axis=1)
    dx = mx.concatenate(list(reversed(reversed_dx)), axis=1)
    mx.eval(y, dx)
    return [y, convolution, recurrent], [dx, d_conv, d_rec, *accumulated]
