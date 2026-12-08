"""Reconstruct trained residual updates on stored real 27B activations using NumPy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np
from safetensors.numpy import load_file


def stored_positions(root):
    rows=[]
    progress=json.loads((root/"progress.json").read_text())
    if not progress["bounds"] or any(value!=63 for value in progress["bounds"]):
        raise ValueError("Expected complete stage-63 activations")
    for path in sorted((root/"63").glob("*.safetensors")):
        with path.open("rb") as stream:
            length,=struct.unpack("<Q",stream.read(8))
            header=json.loads(stream.read(length))
            header.pop("__metadata__",None)
            for entry in (header[key] for key in sorted(header,key=int)):
                if entry["dtype"]!="BF16":
                    raise ValueError("Unexpected activation encoding")
                width=entry["shape"][-1]
                end=entry["data_offsets"][-1]
                stream.seek(8+length+end-2*width)
                raw=np.frombuffer(stream.read(2*width),dtype="<u2").astype(np.uint32)
                rows.append((raw<<16).view(np.float32))
    return np.stack(rows),progress["identity"]["input"]


def bf16(values):
    bits=values.astype(np.float32,copy=False).view(np.uint32)
    bits=bits+0x7fff+((bits>>16)&1)
    return (bits & 0xffff0000).view(np.float32)


def rms(a,epsilon=0.):
    return np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+epsilon)


def distribution(values):
    return [float(np.min(values)),float(np.median(values)),float(np.max(values))]


def directional_cosine(a,b):
    return distribution(np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)))


def measure(initial,weights,iterations,fixed):
    hidden=initial.copy()
    repetitions,updates=[],[]
    for _ in range(iterations):
        entry=initial if fixed else hidden
        direction=entry/rms(entry,1e-6)
        narrow=direction@weights["down.weight"].T
        residual=(narrow/(1+np.exp(-narrow)))@weights["up.weight"].T
        ratio=.12*rms(entry,1e-8)/rms(residual,1e-8)
        gate_logits=direction@weights["gate.weight"].T+weights["gate.bias"]
        gate=1/(1+np.exp(-gate_logits))
        next_hidden=bf16(hidden+bf16(gate*residual*np.minimum(1.,ratio)))
        update=next_hidden-hidden
        updates.append(update)
        repetitions.append({"gate_min_median_max":distribution(gate),"bounded_rows":int(np.sum(ratio<1.)),
                            "gate_logits_min_median_max":distribution(gate_logits),
                            "raw_residual_to_cap_min_median_max":distribution(1/ratio),
                            "relative_update_rms":distribution(rms(update)/rms(initial))})
        hidden=next_hidden
    change=hidden-initial
    return change,{"relative_total_rms":distribution(rms(change)/rms(initial)),"iterations":repetitions,
                   "consecutive_update_cosine":[directional_cosine(a,b) for a,b in zip(updates,updates[1:])]}


def run(args):
    initial,identity=stored_positions(args.prefix)
    result={"scope":"NumPy reconstruction of pre-block residuals on saved native stage-63 last positions",
            "activation_input_sha256":identity,"positions":len(initial),"hidden_rms":distribution(rms(initial)),"arms":{}}
    for epoch in (1,3):
        changes={}
        details={}
        for arm in ("recurrent","additive"):
            path=args.adapter/arm/f"epoch-{epoch}.safetensors"
            receipt=json.loads(path.with_suffix(".json").read_text())
            digest=sha256(path.read_bytes()).hexdigest()
            if digest!=receipt["weights_sha256"]:
                raise ValueError(f"{path} differs from its manifest")
            weights=load_file(path)
            iterations=receipt["identity"]["recurrent_iterations"]
            changes[arm],metrics=measure(initial,weights,iterations,arm=="additive")
            details[arm]=metrics|{"weights_sha256":digest}
            if arm=="recurrent":
                forced, _=measure(initial,weights,iterations,True)
                details["same_weights_fixed_input"]={
                    "total_update_cosine":directional_cosine(changes[arm],forced),
                    "relative_change_from_disabling_feedback_rms":distribution(rms(changes[arm]-forced)/rms(initial))}
        a,b=changes["recurrent"],changes["additive"]
        details["direction_cosine_min_median_max"]=directional_cosine(a,b)
        result["arms"][str(epoch)]=details
    args.report.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("prefix","adapter","report"):
        cli.add_argument(key,type=Path)
    run(cli.parse_args())
