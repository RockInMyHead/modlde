"""Measure local A8 Jacobian gains on the saved native V6 activation positions."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from benchmarks.v6_residual_geometry import bf16, distribution, rms


def audit(hidden, weights):
    steps = []
    for _ in range(2):
        normalized = hidden / rms(hidden, 1e-6)
        inner = normalized @ weights["down.weight"].T
        raw = (inner / (1 + np.exp(-inner))) @ weights["up.weight"].T
        cap = .12 * rms(hidden, 1e-8)
        size = rms(raw, 1e-8)
        ratio = cap / size
        logits = normalized @ weights["gate.weight"].T + weights["gate.bias"]
        tail = np.exp(-logits.astype(np.float64))
        gate = 1 / (1 + np.exp(-logits))
        # Derivative along rescaling of the raw residual, holding the incoming state fixed.
        radial_hard = np.where(ratio < 1, ratio * 1e-8 / size**2, 1.)
        radial_soft = (1 + (size / cap)**2)**-1.5
        steps.append({
            "clipped": int(np.sum(ratio < 1)),
            "sigmoid_derivative_fp32": distribution(gate * (1 - gate)),
            "sigmoid_derivative_fp64": distribution(tail / (1 + tail)**2),
            "hard_radial_gain": distribution(radial_hard),
            "hard_tangential_gain": distribution(np.minimum(1, ratio)),
            "soft_radial_gain": distribution(radial_soft),
        })
        hidden = bf16(hidden + bf16(gate * raw * np.minimum(1, ratio)))
    return steps


if __name__ == "__main__":
    from benchmarks.v6_residual_geometry import stored_positions

    parser = argparse.ArgumentParser()
    for name in ("prefix", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    states, fingerprint = stored_positions(args.prefix)
    result = {"scope": "Local derivatives at existing V6 checkpoints, without loss backpropagation",
              "positions": len(states), "activation_input_sha256": fingerprint,
              "iterations": audit(states, load_file(args.weights))}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
