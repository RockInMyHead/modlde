"""Disk-backed speculative DeltaNet snapshots, holding one recurrent state at a time."""
from dataclasses import dataclass
import fcntl
import os
from tempfile import TemporaryFile

import mlx.core as mx
import numpy as np


@dataclass(frozen=True)
class Saved:
    offset: int
    size: int
    shape: tuple
    dtype: object
    bfloat16: bool


class TrialStore:
    def __init__(self, path, budget=1024**3):
        self.stream = TemporaryFile(dir=path, buffering=0)
        fcntl.fcntl(self.stream.fileno(), fcntl.F_NOCACHE, 1)
        self.budget = budget
        self.written = self.read = 0

    def close(self):
        self.stream.close()

    def save(self, array):
        if array is None:
            return None
        bfloat = array.dtype == mx.bfloat16
        view = array.view(mx.uint16) if bfloat else array
        values = np.asarray(view, order="C")
        chunk = memoryview(values).cast("B")
        if self.written+len(chunk) > self.budget:
            raise RuntimeError("Speculative snapshot exceeded scratch budget")
        saved = Saved(self.written,len(chunk),tuple(values.shape),values.dtype,bfloat)
        while chunk:
            used = self.stream.write(chunk)
            if not used:
                raise IOError("Short write to the snapshot spool")
            chunk = chunk[used:]
        self.written += saved.size
        return saved

    def load(self, saved):
        if saved is None:
            return None
        data = os.pread(self.stream.fileno(),saved.size,saved.offset)
        if len(data)!=saved.size:
            raise IOError("Short read from the snapshot spool")
        array = mx.array(np.frombuffer(data,dtype=saved.dtype).reshape(saved.shape))
        self.read += saved.size
        if saved.bfloat16:
            array=array.view(mx.bfloat16)
        mx.eval(array)
        return array

    def snapshot(self, snapshot):
        if snapshot is None:
            return None
        values,padding,lengths=snapshot
        return tuple(self.save(value) for value in values),self.save(padding),self.save(lengths)

    def restore(self, snapshot):
        if snapshot is None:
            return None
        values,padding,lengths=snapshot
        return tuple(self.load(value) for value in values),self.load(padding),self.load(lengths)
