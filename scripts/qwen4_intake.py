"""Inspect pinned Qwen4 model metadata without running remote model code."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

REPOS=(
 "mlx-community/Qwen4-35B-A3B-3bit-text",
 "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
 "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
)
LIMIT=2*1024**2


def get(url):
    with urlopen(url,timeout=12) as response:
        payload=response.read(LIMIT+1)
    if len(payload)>LIMIT:
        raise ValueError(f"Oversize metadata at {url}")
    return payload


def sample(repo):
    meta=json.loads(get(f"https://huggingface.co/api/models/{repo}"))
    rev=meta["sha"]
    tree=json.loads(get(f"https://huggingface.co/api/models/{repo}/tree/{rev}"))
    chunks={item["path"]:item["size"] for item in tree if item["path"].endswith(".safetensors")}
    root=f"https://huggingface.co/{repo}/resolve/{rev}"
    config_raw=get(root+"/config.json")
    config=json.loads(config_raw)
    index_raw=get(root+"/model.safetensors.index.json")
    keys=json.loads(index_raw)["weight_map"]
    quant=config.get("quantization",{})
    text=config.get("text_config",config)
    groups={}
    for key in ("ngram","ple","mlp.gate","vision","mtp","qkv","embed_tokens"):
        matches=[name for name in keys if key in name]
        groups[key]={"keys":len(matches),"example":next(iter(matches),None)}
    return {"repo":repo,"revision":rev,"bytes_on_disk":sum(chunks.values()),"shards":chunks,
            "config_sha256":sha256(config_raw).hexdigest(),"index_sha256":sha256(index_raw).hexdigest(),
            "format":config.get("model_type"),"text_format":text.get("model_type"),
            "router_and_peel_config":{k:v for k,v in text.items() if isinstance(v,(str,int,bool)) and
                        any(term in k for term in ("ple","ngram","expert","routing","head_dim"))},
            "quant_defaults":{k:v for k,v in quant.items() if not isinstance(v,dict)},
            "quant_overrides":sum(isinstance(v,dict) for v in quant.values()),
            "weight_groups":groups,"card":f"https://huggingface.co/{repo}/tree/{rev}"}


if __name__=="__main__":
    with ThreadPoolExecutor() as pool:
        result=list(pool.map(sample,REPOS))
    path=Path("reports/v2-qwen4-intake.json")
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    for item in result:
        print(item["repo"],item["revision"],item["bytes_on_disk"],
              item["format"],item["text_format"],item["quant_defaults"],item["quant_overrides"])
