"""Stage pinned public Qwen4 assets without loading weights."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

REVISION = "95e250a45e26d247056b33964ccea908bc3ac1cf"
BASE = "https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp/resolve/"


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return None
    lfs = entry.get("lfs")
    digest = hashlib.sha256()
    git = hashlib.sha1(f"blob {entry['size']}\0".encode())
    with path.open("rb") as stream:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 1)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            if not lfs:
                git.update(block)
    expected = lfs["sha256"] if lfs else entry["blobId"]
    actual = digest.hexdigest() if lfs else git.hexdigest()
    if actual != expected:
        raise ValueError(f"Hash mismatch: {path.name}")
    return digest.hexdigest()


def main():
    manifest = json.loads(Path("qwen4-model-manifest.json").read_bytes())
    if manifest["sha"] != REVISION:
        raise ValueError("Unexpected revision")
    dest = Path("models/qwen4-oQ3e")
    dest.mkdir(parents=True, exist_ok=True)
    records = {}
    for entry in manifest["siblings"]:
        name = entry["rfilename"]
        if Path(name).name != name or name.startswith("."):
            continue
        path = dest / name
        digest = verify(path, entry)
        if digest is None:
            incoming = path.with_suffix(path.suffix + ".part")
            if not incoming.exists() or incoming.stat().st_size < entry["size"]:
                subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "1800", "-C", "-",
                                "-o", str(incoming), f"{BASE}{REVISION}/{name}"], check=True)
            digest = verify(incoming, entry)
            if not digest:
                raise ValueError(f"Incomplete asset: {name}")
            incoming.replace(path)
        records[name] = {"size": entry["size"], "sha256": digest}
        print(name, entry["size"], flush=True)
    Path("qwen4-verified.json").write_text(json.dumps({"revision": REVISION, "files": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
