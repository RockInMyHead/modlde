"""Experimental source-conditioned residual before a native decoder block."""
import mlx.core as mx
import mlx.nn as nn

from model.cross_attention_v4 import LegalSourceAttention


class SourceReasoningV7(LegalSourceAttention):
    def __init__(self, hidden, width=128, passes=2, fixed_input=False):
        if width not in (128, 256, 512) or passes not in (1, 2):
            raise ValueError("Unsupported V7 width or pass count")
        super().__init__(hidden, width)
        self.passes = passes
        self.fixed_input = fixed_input
        self.fusion = nn.Linear(2 * width, width)
        self.iteration = nn.Embedding(passes, width)
        self.alpha = mx.full((passes,), .1)

    def read(self, hidden, evidence, first):
        if evidence is None:
            return hidden
        keys, values = evidence
        original = hidden[:, first:]
        state = original
        for index in range(self.passes):
            entry = original if self.fixed_input else state
            query = self.query(self.normalize(entry))
            attention = mx.softmax((query @ keys.transpose(0, 2, 1)) * self.scale, axis=-1)
            fused = self.fusion(mx.concatenate([query, attention @ values], axis=-1))
            update = self.alpha[index] * self.output(nn.silu(fused + self.iteration.weight[index]))
            cap = self.limit * mx.sqrt(mx.mean(entry.astype(mx.float32)**2, axis=-1, keepdims=True) + 1e-8)
            update = update / mx.sqrt(1 + mx.mean(update**2, axis=-1, keepdims=True) / cap**2)
            state = state + update.astype(state.dtype)
        return mx.concatenate([hidden[:, :first], state], axis=1)
