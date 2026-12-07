"""Read only source-token states from the frozen 27B prefix."""
import mlx.core as mx
import mlx.nn as nn


class LegalSourceAttention(nn.Module):
    def __init__(self, hidden, width=64, limit=.12):
        super().__init__()
        self.query = nn.Linear(hidden, width, bias=False)
        self.key = nn.Linear(hidden, width, bias=False)
        self.value = nn.Linear(hidden, width, bias=False)
        self.output = nn.Linear(width, hidden, bias=False)
        self.output.weight = mx.zeros_like(self.output.weight)
        self.scale = width ** -.5
        self.limit = limit

    @staticmethod
    def normalize(x):
        return mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)

    def source(self, hidden, span):
        if span is None:
            return None
        first, end = span
        if not 0 <= first < end <= hidden.shape[1]:
            raise ValueError("Invalid source token span")
        normalized = self.normalize(hidden[:, first:end])
        return self.key(normalized), self.value(normalized)

    def read(self, hidden, evidence, first):
        if evidence is None:
            return hidden
        keys, values = evidence
        suffix = hidden[:, first:]
        queries = self.query(self.normalize(suffix))
        weights = mx.softmax((queries @ keys.transpose(0, 2, 1)) * self.scale, axis=-1)
        update = self.output(weights @ values)
        before = suffix.astype(mx.float32)
        bound = self.limit * mx.sqrt(mx.mean(before**2, axis=-1, keepdims=True) + 1e-8)
        size = mx.sqrt(mx.mean(update**2, axis=-1, keepdims=True) + 1e-8)
        residual = (update * mx.minimum(1., bound / size)).astype(hidden.dtype)
        return mx.concatenate([hidden[:, :first], suffix + residual], axis=1)

    def __call__(self, hidden, span, first):
        if span is not None and span[1] > first:
            raise ValueError("Evidence must end before the first answer position")
        return self.read(hidden, self.source(hidden, span), first)
