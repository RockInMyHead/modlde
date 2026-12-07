"""Bounded loader for the native MLX Qwen3.8-27B checkpoint."""
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
from time import monotonic
from urllib.request import urlopen

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs, create_attention_mask, create_ssm_mask
from mlx_lm.utils import load_tokenizer

MIB = 1024**2
BLOCK = re.compile(r"^language_model\.model\.layers\.(\d+)\.")
EMBED = "language_model.model.embed_tokens."
NORM = "language_model.model.norm."
HEAD = "language_model.lm_head."
DTYPES = {"BF16": "u2", "F16": "f2", "F32": "f4", "U32": "u4", "I64": "i8"}


def log(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)


class StudioBudget:
    def __init__(self, budget=3072, growth=128):
        self.budget = budget
        self.growth = growth
        self.baseline = self._swap()
        mx.set_memory_limit(budget*MIB)
        mx.set_cache_limit(64*MIB)
        self.check("preflight", health=True)

    @staticmethod
    def _swap():
        value = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
        amount, unit = re.search(r"used\s*=\s*([0-9.]+)([KMG])", value).groups()
        return float(amount)*{"K": 1/1024, "M": 1, "G": 1024}[unit]

    def check(self, phase, health=False):
        level = int(subprocess.check_output(
            ["/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level"], text=True))
        state = subprocess.check_output(["/usr/bin/memory_pressure","-Q"],text=True)
        free = int(re.search(r"free percentage:\s*(\d+)%",state)[1])
        swap = self._swap()
        peak = round(mx.get_peak_memory()/MIB,2)
        sample = dict(stage=phase,pressure_level=level,free_percent=free,swap_mib=swap,
                      swap_delta_mib=round(swap-self.baseline,2),mlx_peak_mib=peak)
        if level!=1 or free<30 or swap-self.baseline>self.growth or peak>self.budget:
            log(phase="guard_stop",**sample)
            raise RuntimeError("Experiment stopped by Studio memory guard")
        if health:
            with urlopen("http://127.0.0.1:8768/status",timeout=8) as response:
                status=json.load(response)
            if not status["ready"] or status["parameters_billion"]!=27:
                raise RuntimeError("Production health check failed")
        return sample


class Checkpoint:
    def __init__(self, root):
        self.root=Path(root).resolve()
        config_bytes=(self.root/"config.json").read_bytes()
        config=json.loads(config_bytes)
        quant=config["quantization"]
        self.quant={key:quant[key] for key in ("bits","group_size","mode")}
        self.args=TextModelArgs.from_dict(config["text_config"])
        if self.quant!={"bits":4,"group_size":64,"mode":"affine"} or self.args.num_hidden_layers!=64:
            raise ValueError("Expected the pinned MLX 4-bit 27B")
        self.table={}
        self.groups=defaultdict(list)
        self.file_paths={}
        for file in sorted(self.root.glob("*.safetensors")):
            with file.open("rb") as stream:
                size,=struct.unpack("<Q",stream.read(8))
                if not 0<size<8*MIB:
                    raise ValueError("Invalid safetensors header")
                tensors=json.loads(stream.read(size))
            if tensors.pop("__metadata__",{}).get("format")!="mlx":
                raise ValueError("Only native MLX tensors are supported")
            for name,data in tensors.items():
                if name in self.table:
                    raise ValueError(f"Duplicated tensor {name}")
                start,end=data["data_offsets"]
                self.table[name]=(file,size+8+start,data["shape"],data["dtype"],end-start)
                match=BLOCK.match(name)
                if match:
                    self.groups[int(match[1])].append(name)
            self.file_paths[file.name]=str(file.resolve())
        if set(self.groups)!=set(range(64)):
            raise ValueError("Incomplete checkpoint")
        if any(self.table[name][2][-1] != 1 for name in self.table if name.endswith(".conv1d.weight")):
            raise ValueError("Unconverted conv1d")
        self.fingerprint=hashlib.sha256(config_bytes+(self.root/"model.safetensors.index.json").read_bytes()).hexdigest()

    def tensor(self,name,rows=None):
        shape,dtype,data=self.read_raw(name,rows)
        return tensor_array(shape,dtype,data)

    def read_raw(self,name,rows=None):
        file,offset,shape,dtype,size=self.table[name]
        with file.open("rb",buffering=0) as stream:
            fcntl.fcntl(stream.fileno(),fcntl.F_NOCACHE,1)
            if rows is None:
                data=os.pread(stream.fileno(),size,offset)
            else:
                width=size//shape[0]
                data=b"".join(os.pread(stream.fileno(),width,offset+int(index)*width) for index in rows)
                shape=[len(rows),*shape[1:]]
        if len(data)!=int(np.prod(shape))*np.dtype(DTYPES[dtype]).itemsize:
            raise OSError(f"Incomplete tensor {name}")
        return shape,dtype,data

    def export_metadata(self):
        return {"root":str(self.root),"table":{key:list(value[1:]) for key,value in self.table.items()},
                "groups":dict(self.groups),"files":self.file_paths,"fingerprint":self.fingerprint}

    def embedding_table(self,ids):
        unique=np.unique(np.array(ids,dtype=np.int32))
        q,s,b=[self.tensor(EMBED+name,unique) for name in ("weight","scales","biases")]
        embedded=mx.dequantize(q,s,b,**self.quant)
        mx.eval(embedded)
        return unique,embedded

    def embedding(self,input_ids):
        unique,embedded=self.embedding_table(input_ids)
        result=embedded[mx.array(np.searchsorted(unique,np.array(input_ids,dtype=np.int32)))][None]
        mx.eval(result)
        return result


def tensor_array(shape,dtype,data):
    result=mx.array(np.frombuffer(data,dtype="<"+DTYPES[dtype]).reshape(shape))
    if dtype=="BF16":
        result=result.view(mx.bfloat16)
    mx.eval(result)
    return result

class ModelParts(Checkpoint):
    """Instantiate resident MLX modules only for requested tensors."""

    def load_module(self,module,names,prefix):
        selected={name.removeprefix(prefix):name for name in names}
        # The checkpoint's native MLX names must match the pinned decoder.
        from mlx.utils import tree_flatten
        required=set(dict(tree_flatten(module.parameters())))
        if required!=set(selected):
            raise ValueError(f"Unexpected tensor layout at {prefix}: {required ^ set(selected)}")
        module.load_weights([(key,self.tensor(src)) for key,src in selected.items()],strict=True)
        module.freeze()
        module.eval()
        return module

    def block(self,index):
        module=DecoderLayer(self.args,index)
        prefix=f"language_model.model.layers.{index}."
        names=self.groups[index]
        present=set(names)
        nn.quantize(module,**self.quant,class_predicate=lambda key,layer:
                    hasattr(layer,"to_quantized") and prefix+key+".scales" in present)
        return self.load_module(module,names,prefix)

    def norm_and_head(self):
        norm=self.load_module(nn.RMSNorm(self.args.hidden_size,eps=self.args.rms_norm_eps),
                              [NORM+"weight"],NORM)
        head=self.load_module(nn.QuantizedLinear(self.args.hidden_size,self.args.vocab_size,bias=False,**self.quant),
                              [key for key in self.table if key.startswith(HEAD)],HEAD)
        return norm,head

    def bytes_for_prefix(self,prefix):
        return sum(row[-1] for key,row in self.table.items() if key.startswith(prefix))

    def manifest(self):
        return {"configuration_and_index_sha256":self.fingerprint,"root":str(self.root),
                "projection_bytes":self.bytes_for_prefix(HEAD),
                "last_layer_bytes":self.bytes_for_prefix("language_model.model.layers.63."),
                "embedding_bytes_on_disk":self.bytes_for_prefix(EMBED),
                "text_bytes_on_disk":self.bytes_for_prefix("language_model."),
                "files":self.file_paths}


class RemoteCheckpoint(ModelParts):
    """Read the same pinned shards over an existing and authenticated SSH socket."""
    def __init__(self,root,reader,host,socket):
        self.root=Path(root).resolve()
        config_bytes=(self.root/"config.json").read_bytes()
        config=json.loads(config_bytes)
        self.quant={key:config["quantization"][key] for key in ("bits","group_size","mode")}
        self.args=TextModelArgs.from_dict(config["text_config"])
        quoted=shlex.quote(reader)
        command=f'cd {quoted} && "$HOME/vindex-studio/venv/bin/python" -Bu -m model.serve27 "$HOME/vindex-studio/model27-current"'
        self.process=subprocess.Popen(["/usr/bin/ssh","-S",socket,"-o","BatchMode=yes","-o","ProxyCommand=false",host,command],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        metadata=json.loads(self.process.stdout.readline())
        self.fingerprint=metadata["fingerprint"]
        self.origin=metadata["root"]
        self.table={key:(None,*value) for key,value in metadata["table"].items()}
        self.groups={int(key):value for key,value in metadata["groups"].items()}
        self.file_paths=metadata["files"]
        expected=hashlib.sha256(config_bytes+(self.root/"model.safetensors.index.json").read_bytes()).hexdigest()
        if self.fingerprint!=expected or self.args.num_hidden_layers!=64:
            self.close()
            raise ValueError("Remote model does not match local tokenizer metadata")

    def read_raw(self,name,rows=None):
        request={"tensor":name,"rows":[int(i) for i in rows] if rows is not None else None}
        self.process.stdin.write(json.dumps(request,separators=(",",":")).encode()+b"\n")
        self.process.stdin.flush()
        entry=json.loads(self.process.stdout.readline())
        data=self.process.stdout.read(entry["bytes"])
        if len(data)!=entry["bytes"]:
            raise OSError(f"Remote tensor {name} incomplete")
        return entry["shape"],entry["dtype"],data

    def manifest(self):
        return super().manifest() | {"root":self.origin,"mode":"streamed over trusted SSH"}

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=20)


def open_checkpoint(root):
    if reader:=os.environ.get("VINDEX_27_READER"):
        return RemoteCheckpoint(root,reader,os.environ["VINDEX_27_HOST"],os.environ["VINDEX_27_SSH_SOCKET"])
    return ModelParts(root)


def step(block, hidden, cache=None):
    mask=create_ssm_mask(hidden,cache) if block.is_linear else create_attention_mask(hidden,cache)
    return block(hidden,mask=mask,cache=cache)


def stream_prefix(checkpoint, rows, upto, guard):
    started=monotonic()
    unique,table=checkpoint.embedding_table([token for row in rows for token in row["tokens"]])
    hidden=[table[mx.array(np.searchsorted(unique,row["tokens"]))][None] for row in rows]
    mx.eval(hidden)
    del table
    for layer_index in range(upto):
        block=checkpoint.block(layer_index)
        next_hidden=[]
        for values in hidden:
            result=step(block,values)
            mx.eval(result)
            next_hidden.append(result)
        hidden=next_hidden
        del block
        mx.clear_cache()
        sample=guard.check(f"frozen_layer_{layer_index}",health=layer_index%8==0)
        if layer_index%8==0 or layer_index==upto-1:
            log(phase="prefix",layer=layer_index,examples=len(rows),seconds=round(monotonic()-started,2),**sample)
    return hidden


def new_cache(index):
    return KVCache() if (index+1)%4==0 else ArraysCache(size=2)
