"""Measure stored parameter counts and compare active weights with the base."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import mmap
from pathlib import Path
import struct
import subprocess
from urllib.request import urlopen


def header(path):
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if not 0 < size < 8 * 1024**2:
            raise ValueError(f"Bad safetensors header: {path.name}")
        table = json.loads(stream.read(size))
    return size + 8, {key: value for key, value in table.items() if key != "__metadata__"}


def bytes_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        while content := reader.read(1024**2):
            digest.update(content)
    return digest.hexdigest()


def inventory(path):
    config = json.loads((path/"config.json").read_text())
    text = config.get("text_config", config)
    shapes = {}
    storage = Counter()
    parts = Counter()
    group_size = config["quantization"]["group_size"]
    bits = config["quantization"]["bits"]
    for file in sorted(path.glob("*.safetensors")):
        _, table = header(file)
        for key, value in table.items():
            shape = value["shape"]
            size = math.prod(shape)
            left,right = value["data_offsets"]
            storage[value["dtype"]] += right-left
            if key.endswith((".scales", ".biases")):
                continue
            if key.endswith(".weight") and (scales:=table.get(key.removesuffix(".weight")+".scales")):
                logical_dim = scales["shape"][-1] * group_size
                assert value["dtype"]=="U32" and shape[-1]*(32//bits)==logical_dim
                size *= 32//bits
                shape = [*shape[:-1],logical_dim]
            component = "vision" if key.startswith("vision_tower.") else "text"
            if ".mtp." in key or key.startswith("mtp."):
                component="mtp"
            parts[component] += size
            shapes[key] = shape
    interesting=("embed_tokens.weight",".0.linear_attn.in_proj_qkv.weight",".3.self_attn.q_proj.weight",
                 ".3.self_attn.k_proj.weight",".3.self_attn.v_proj.weight",".3.self_attn.o_proj.weight",
                 ".3.mlp.gate_proj.weight",".3.mlp.down_proj.weight",".model.norm.weight","lm_head.weight")
    return {
        "path": str(path.resolve()), "model_type": config["model_type"],
        "physical_bytes": sum(file.stat().st_size for file in path.glob("*.safetensors")),
        "storage_occupied_by_dtype": dict(storage), "parameters": dict(parts),
        "architecture": {key: text.get(key) for key in
                         ("hidden_size","num_hidden_layers","intermediate_size","vocab_size",
                          "max_position_embeddings","num_attention_heads","num_key_value_heads","head_dim",
                          "linear_num_key_heads","linear_num_value_heads","linear_key_head_dim","linear_value_head_dim",
                          "linear_conv_kernel_dim","tie_word_embeddings","attn_output_gate","mtp_num_hidden_layers")},
        "layer_types": dict(Counter(text.get("layer_types", []))),
        "quantization": config["quantization"], "representative_logical_shapes":
        {key: value for key, value in shapes.items() if key.endswith(interesting)},
        "config_sha256": bytes_hash(path/"config.json"),
    }


def changed_tensors(base, active):
    changed = {}
    for before in sorted(base.glob("*.safetensors")):
        after = active/before.name
        if before.samefile(after):
            continue
        a, old = header(before)
        b, new = header(after)
        assert old.keys() == new.keys()
        with before.open("rb") as aa, after.open("rb") as bb:
            with mmap.mmap(aa.fileno(),0,access=mmap.ACCESS_READ) as mm_a, mmap.mmap(bb.fileno(),0,access=mmap.ACCESS_READ) as mm_b:
                for key, entry in old.items():
                    assert entry["shape"] == new[key]["shape"] and entry["dtype"] == new[key]["dtype"]
                    left, right = entry["data_offsets"]
                    other = new[key]["data_offsets"][0]
                    block = 4*1024**2
                    for offset in range(0,right-left,block):
                        length = min(block,right-left-offset)
                        x = a+left+offset
                        y = b+other+offset
                        if mm_a[x:x+length]!=mm_b[y:y+length]:
                            changed[key] = {"shape": entry["shape"],"dtype": entry["dtype"],"shard": before.name}
                            break
    return changed


def audit(root):
    base, active, draft = (root/name for name in ("model27","model27-current","draft2"))
    status = json.load(urlopen("http://127.0.0.1:8768/status",timeout=5))
    result = {
        "python_packages": {key: importlib.metadata.version(key) for key in ("mlx","mlx-lm","transformers")},
        "hardware_bytes": int(subprocess.check_output(["/usr/sbin/sysctl","-n","hw.memsize"])),
        "serving_status": status,
        "serving": inventory(active), "draft": inventory(draft),
        "changed_tensors": changed_tensors(base,active),
        "base_path_for_restore": str(base.resolve()),
        "active_path_for_restore": str(active.resolve()),
        "production_file_sha256": {name: bytes_hash(root/name) for name in (
            "bin/start-chat","app/chat27.py","app/chat27.html","app/memory27.py","app/migration27.py",
            "app/higher_court27.py","app/pipeline_weights.py","app/draft27.py")},
    }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("studio_root",type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.studio_root),ensure_ascii=False,indent=2))
