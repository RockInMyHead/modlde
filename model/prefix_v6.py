"""Resumable native prefix with a single complete activation generation on disk."""
import fcntl
import json
from pathlib import Path
import struct
from time import monotonic

import mlx.core as mx
import numpy as np

from model.stream27 import log, step, tensor_array
from model.stream_engine import ActivationStore, atomic_json, pinned_inputs, staged_layers


class ShardedPrefix:
    def __init__(self, root, rows, fingerprint, width=16, stop=63):
        self.root, self.width, self.stop = Path(root), width, stop
        self.rows = rows
        self.count = (len(rows) + width - 1) // width
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "progress.json"
        identity = {"input": pinned_inputs(rows, fingerprint), "shard_rows": width, "stop": stop}
        if self.manifest.exists():
            self.progress = json.loads(self.manifest.read_text())
            if self.progress["identity"] != identity or len(self.progress["bounds"]) != self.count:
                raise ValueError("Prefix scratch belongs to a different checkpoint or input set")
        else:
            self.progress = {"identity": identity, "bounds": [-1] * self.count, "secs": 0.,
                             "bytes_read": 0, "bytes_written": 0}
        for shard, boundary in enumerate(self.progress["bounds"]):
            if not -1 <= boundary <= stop or boundary >= 0 and not self.file(shard, boundary).is_file():
                raise ValueError("A committed activation shard is unavailable")
            if boundary > 0:
                (self.root / f"{boundary-1:02}" / f"{shard:04}.safetensors").unlink(missing_ok=True)

    def file(self, shard, boundary):
        return self.root / f"{boundary:02}" / f"{shard:04}.safetensors"

    def commit(self, shard, boundary, values, old_bytes, start):
        size = ActivationStore(self.root / f"{boundary:02}").write(shard, values)
        previous = self.progress["bounds"][shard]
        self.progress["bytes_read"] += old_bytes
        self.progress["bytes_written"] += size
        self.progress["secs"] += monotonic() - start
        self.progress["bounds"][shard] = boundary
        atomic_json(self.manifest, self.progress)
        if previous >= 0:
            self.file(shard, previous).unlink()

    def build(self, checkpoint, layer_reader, guard):
        if -1 in self.progress["bounds"]:
            for shard, boundary in enumerate(self.progress["bounds"]):
                if boundary != -1:
                    continue
                started = monotonic()
                batch = self.rows[shard*self.width:(shard+1)*self.width]
                unique, embedding = checkpoint.embedding_table([t for row in batch for t in row["tokens"]])
                values = [embedding[mx.array(np.searchsorted(unique, row["tokens"]))][None] for row in batch]
                self.commit(shard, 0, values, 0, started)
                del values, embedding
                guard.check("v6_embeddings")
            mx.clear_cache()
        with staged_layers(range(min(self.progress["bounds"]), self.stop), layer_reader, True) as staged:
            for index, raw in staged:
                guard.check(f"v6_prefix_before_{index}", health=index % 8 == 0)
                block = raw.block(index)
                for shard, boundary in enumerate(self.progress["bounds"]):
                    if boundary != index:
                        continue
                    started = monotonic()
                    old_bytes = self.file(shard, index).stat().st_size
                    inputs = ActivationStore(self.root / f"{index:02}").read(shard)
                    outputs = []
                    for hidden in inputs:
                        output = step(block, hidden)
                        mx.eval(output)
                        outputs.append(output)
                    self.commit(shard, index + 1, outputs, old_bytes, started)
                    del inputs, outputs, hidden, output
                    if shard % 8 == 0:
                        guard.check(f"v6_prefix_{index}_shard_{shard}")
                del raw, block
                mx.clear_cache()
                log(phase="v6_prefix", layer=index, shards=self.count, examples=len(self.rows),
                    seconds=round(self.progress["secs"], 2), memory=guard.check(f"v6_prefix_after_{index}"))

    def read(self, index):
        shard, offset = divmod(index, self.width)
        if self.progress["bounds"][shard] != self.stop:
            raise RuntimeError("The requested prefix shard has not reached the frozen boundary")
        return read_activation(self.file(shard, self.stop),offset)


def read_activation(path, offset):
    with path.open("rb", buffering=0) as source:
        fcntl.fcntl(source.fileno(), fcntl.F_NOCACHE, 1)
        size, = struct.unpack("<Q", source.read(8))
        field = json.loads(source.read(size))[str(offset)]
        lo, hi = field["data_offsets"]
        source.seek(8 + size + lo)
        data = source.read(hi - lo)
    if len(data) != hi - lo:
        raise OSError("Incomplete activation payload")
    return tensor_array(field["shape"], field["dtype"], data)
