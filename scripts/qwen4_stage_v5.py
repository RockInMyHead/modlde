"""Stage and verify the pinned text-only snapshot without loading tensors."""
import argparse
import json
import os
from pathlib import Path
import shutil

from benchmarks.v4_qwen4 import verify_assets, write_report


def stage(args):
    bundle = json.loads(args.catalog.read_text())[0]
    tokenizer = json.loads(args.tokenizers.read_text())["bundles"][bundle["repo"]]
    if tokenizer["rev"] != bundle["revision"]:
        raise ValueError("Weights and tokenizer must use the same pinned revision")
    files = sorted({"config.json", "model.safetensors.index.json", *bundle["shards"], *tokenizer["files"]})
    args.snapshot.mkdir(parents=True, exist_ok=True)
    missing_bytes = sum(size for name, size in bundle["shards"].items()
                        if not (args.snapshot / name).is_file() or (args.snapshot / name).stat().st_size != size)
    if shutil.disk_usage(args.snapshot).free < missing_bytes + 5 * 1024**3:
        raise RuntimeError("Not enough free space for the staged weights and scratch")

    report = {"repo": bundle["repo"], "revision": bundle["revision"], "files": files,
              "weight_bytes": bundle["bytes_on_disk"], "verified": False}
    write_report(args.report, report)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import snapshot_download

    snapshot_download(bundle["repo"], revision=bundle["revision"], local_dir=args.snapshot,
                      allow_patterns=files, token=False, max_workers=args.workers)
    verify_assets(bundle, args.snapshot, tokenizer)
    write_report(args.report, {**report, "verified": True})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for argument in ("catalog", "tokenizers", "snapshot", "report"):
        cli.add_argument(argument, type=Path)
    cli.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    stage(cli.parse_args())
