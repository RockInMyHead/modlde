"""Cross-check snapshot shard headers and summarize mapped tensor groups."""
import json
from pathlib import Path


def main():
    root = Path("models/qwen4-oQ3e")
    receipt = json.loads(Path("qwen4-verified.json").read_bytes())
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    shards = sorted(set(index.values()))
    if len(shards) != 7:
        raise ValueError(f"Unexpected shard set: {shards}")
    totals = {"all": 0, "ngram": 0, "mtp": 0}
    counts = dict.fromkeys(totals, 0)
    for name in shards:
        with (root / name).open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length < 32 * 1024**2:
                raise ValueError(name)
            tensors = json.loads(stream.read(length))
        tensors.pop("__metadata__", None)
        if set(tensors) != {key for key, shard in index.items() if shard == name}:
            raise ValueError(f"Tensor mapping mismatch: {name}")
        previous = 0
        for key, entry in sorted(tensors.items(), key=lambda row: row[1]["data_offsets"][0]):
            start, end = entry["data_offsets"]
            if previous != start or end < start:
                raise ValueError(f"Invalid tensor extent: {key}")
            previous = end
            totals["all"] += end - start
            counts["all"] += 1
            for group, matched in (
                ("ngram", ".ngram_embedding." in key),
                ("mtp", key.startswith(("mtp.", "model.mtp.", "language_model.mtp.", "language_model.model.mtp."))),
            ):
                if matched:
                    totals[group] += end - start
                    counts[group] += 1
        if previous + 8 + length != receipt["files"][name]["size"]:
            raise ValueError(f"Length mismatch: {name}")
    config = json.loads((root / "config.json").read_bytes())
    report = {"revision": receipt["revision"], "types": config["architectures"],
              "tensor_group_bytes": totals, "tensor_group_counts": counts, "file_count": len(shards),
              "residency_status": "header_only"}
    Path("qwen4-layout.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
