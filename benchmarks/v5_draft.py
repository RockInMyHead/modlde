"""Private proposal worker. Only the target model can emit benchmark tokens."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache


def remember(cache):
    if isinstance(cache, ArraysCache):
        values, padding, lengths = cache.state
        return tuple(values), padding, lengths
    if isinstance(cache, KVCache):
        return None
    raise TypeError(f"Unsupported cache {type(cache).__name__}")


def rewind(cache, snapshot, count):
    if not count:
        return
    if isinstance(cache, ArraysCache):
        values, padding, lengths = snapshot
        cache.state = list(values), padding, lengths
    elif isinstance(cache, KVCache):
        if cache.trim(count) != count:
            raise RuntimeError("Attention cache could not be restored")
    else:
        raise TypeError(f"Unsupported cache {type(cache).__name__}")


def vocab(path):
    data = json.loads(path.read_text())
    return data["model"]["vocab"] | {token["content"]: token["id"] for token in data["added_tokens"]}


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib_file(stream)


def hashlib_file(stream):
    digest = sha256()
    while data := stream.read(4 * 1024**2):
        digest.update(data)
    return digest.hexdigest()


def serve(path, reference):
    budget = 2220 * 1024**2
    mx.set_memory_limit(budget)
    mx.set_cache_limit(32 * 1024**2)
    if vocab(path / "tokenizer.json") != vocab(reference):
        raise ValueError("Draft token IDs differ from the target")
    checkpoint_hash = fingerprint(path / "model.safetensors")
    model, _ = load_model(path, trust_remote_code=False)
    states, trials = {}, {}
    print(json.dumps({"ready": True, "sha256": checkpoint_hash}), flush=True)

    def advance(cache, tokens):
        logits = model(mx.array([tokens]), cache=cache)[0, -1]
        mx.eval(logits, [entry.state for entry in cache])
        return int(mx.argmax(logits).item())

    for line in sys.stdin:
        request = json.loads(line)
        key = request["key"]
        action = request["action"]
        proposals = None
        if action == "init":
            if key in states:
                raise ValueError("Draft sequence is already initialized")
            cache = make_prompt_cache(model)
            for entry in cache:
                remember(entry)
            prefix = request["history"]
            for start in range(0, len(prefix), 128):
                advance(cache, prefix[start:start+128])
            states[key] = cache
        elif action == "propose":
            if key in trials:
                raise ValueError("Uncommitted draft")
            cache = states[key]
            snapshots = []
            proposals = []
            pending = request["token"]
            for _ in range(request["count"]):
                pending = advance(cache, [pending])
                proposals.append(pending)
                snapshots.append([remember(entry) for entry in cache])
            trials[key] = proposals, snapshots
        elif action == "commit":
            proposed, snapshots = trials.pop(key)
            count = request["consumed"]
            cache = states[key]
            if not 1 <= count <= len(proposed)+1:
                raise ValueError("Invalid draft commit offset")
            if count > len(proposed):
                advance(cache, [proposed[-1]])
            elif count < len(proposed):
                for entry, keep in zip(cache, snapshots[count-1], strict=True):
                    rewind(entry, keep, len(proposed)-count)
        elif action == "drop":
            states.pop(key, None)
            trials.pop(key, None)
        else:
            raise ValueError(f"Unknown action {action}")
        mx.clear_cache()
        if mx.get_peak_memory() > budget:
            raise RuntimeError("Draft worker crossed its MLX budget")
        print(json.dumps({"proposals": proposals, "peak_mib": mx.get_peak_memory() / 1024**2}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("draft", type=Path)
    cli.add_argument("target_tokenizer", type=Path)
    options = cli.parse_args()
    serve(options.draft, options.target_tokenizer)
