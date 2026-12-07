"""A trainable residual layer inside the native 27B decoder graph."""
import mlx.core as mx
import mlx.nn as nn


class LegalReasoningBlock(nn.Module):
    def __init__(self, hidden_size, bottleneck=128, iterations=1):
        super().__init__()
        if bottleneck not in (128, 256, 512, 1024) or iterations not in (1, 2, 4):
            raise ValueError("Unsupported reasoning width or iteration count")
        self.iterations = iterations
        self.down = nn.Linear(hidden_size, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, hidden_size, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)
        self.gate = nn.Linear(hidden_size, 1)
        self.gate.weight = mx.zeros_like(self.gate.weight)
        self.gate.bias = mx.zeros_like(self.gate.bias)

    def __call__(self, hidden):
        for _ in range(self.iterations):
            normalized = mx.fast.rms_norm(hidden, None, 1e-6).astype(self.down.weight.dtype)
            update = mx.sigmoid(self.gate(normalized)) * self.up(nn.silu(self.down(normalized)))
            hidden = hidden + update.astype(hidden.dtype)
        return hidden
