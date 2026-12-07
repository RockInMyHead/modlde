"""Verify rejected-token rollback on native Qwen hybrid cache implementations."""
import argparse
from tempfile import TemporaryDirectory
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

from benchmarks.v5_draft import remember, rewind
from benchmarks.v5_trial_store import TrialStore
from model.stream27 import new_cache, step
from model.stream_engine import atomic_json


def check(spool=None):
    mx.random.seed(73221)
    args = TextModelArgs(hidden_size=32, intermediate_size=48, num_attention_heads=4, head_dim=8,
                         num_key_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                         linear_num_key_heads=2, linear_num_value_heads=4, rope_parameters=None)
    layers = [DecoderLayer(args, i) for i in range(4)]
    prompt = mx.random.normal((1,9,args.hidden_size))
    history = [mx.random.normal((1,1,args.hidden_size)) for _ in range(3)]
    correction = mx.random.normal((1,1,args.hidden_size))

    def execute(inputs, caches):
        current = inputs
        snapshots = []
        for layer, cache in zip(layers,caches,strict=True):
            outputs, retained = [], []
            for item in current:
                activation = step(layer,item,cache)
                mx.eval(activation,cache.state)
                state = remember(cache)
                retained.append(spool.snapshot(state) if spool else state)
                outputs.append(activation)
            current = outputs
            snapshots.append(retained)
        return current,snapshots

    report={}
    for count in (1,2,3):
        reference, trial = [[new_cache(i) for i in range(4)] for _ in range(2)]
        execute([prompt],reference)
        execute([prompt],trial)
        expected,_=execute(history[:count],reference)
        proposed,snapshots=execute(history,trial)
        for cache,saved in zip(trial,snapshots,strict=True):
            retained = saved[count-1]
            rewind(cache,spool.restore(retained) if spool else retained,len(history)-count)
        correct,_=execute([correction],reference)
        found,_=execute([correction],trial)
        exact=all(mx.array_equal(a,b).item() for a,b in zip(expected,proposed[:count],strict=True))
        exact=exact and mx.array_equal(correct[0],found[0]).item()
        if not exact:
            raise AssertionError(f"Native rollback diverged for accepted length {count}")
        report[str(count)]={"rejected_tokens":len(history)-count,"exact_output_bits":exact}
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    with TemporaryDirectory() as path:
        spool = TrialStore(path)
        try:
            checks = {"resident":check(),"disk":check(spool)}
            atomic_json(args.output,{"device":str(mx.default_device()),"hybrid_layers":4,
                                    "cases":checks,"disk_written":spool.written,"disk_read":spool.read})
        finally:
            spool.close()
