"""Compute resident placement from the native tensor table and growing cache geometry."""
import argparse
import json
from pathlib import Path

from model.stream27 import EMBED, HEAD, NORM, open_checkpoint


def placement(checkpoint, context):
    args=checkpoint.args
    native=[sum(checkpoint.table[k][-1] for k in checkpoint.groups[i]) for i in range(args.num_hidden_layers)]
    embed=checkpoint.bytes_for_prefix(EMBED)
    end=checkpoint.bytes_for_prefix(HEAD)+checkpoint.bytes_for_prefix(NORM)
    if not embed or not end:
        raise ValueError("Missing native embeddings or output tensors")
    d_k=args.linear_key_head_dim
    d_v=args.linear_value_head_dim
    linear_qkv=2*args.linear_num_key_heads*d_k+args.linear_num_value_heads*d_v
    delta=(args.linear_conv_kernel_dim-1)*linear_qkv*2+args.linear_num_value_heads*d_v*d_k*4
    reserved_context=(context+255)//256*256
    attention=2*args.num_key_value_heads*args.head_dim*reserved_context*2
    config=json.loads((checkpoint.root/"config.json").read_text())["text_config"]
    caches=[delta if kind=="linear_attention" else attention for kind in config["layer_types"]]
    if len(caches)!=len(native):
        raise ValueError("The cached sequence layout does not match the native layer table")
    plans=[]
    for boundary in range(1,len(native)):
        first_weights=embed+sum(native[:boundary])
        second_weights=end+sum(native[boundary:])
        first_cache=sum(caches[:boundary])
        second_cache=sum(caches[boundary:])
        plans.append((max(first_weights+first_cache,second_weights+second_cache),
                      abs((first_weights+first_cache)-(second_weights+second_cache)),boundary,
                      first_weights,second_weights,first_cache,second_cache))
    _,_,cut,wa,wb,ca,cb=min(plans)
    return {"sequence_tokens":context,"allocated_attention_tokens":reserved_context,"cut_after_layer":cut-1,
            "node_a":{"layers":[0,cut-1],"native_weight_bytes":wa,"estimated_cache_bytes":ca,"total_before_workspaces":wa+ca},
            "node_b":{"layers":[cut,len(native)-1],"native_weight_bytes":wb,"estimated_cache_bytes":cb,"total_before_workspaces":wb+cb},
            "hidden_wire_bytes_per_token_bf16":2*args.hidden_size}


def run(args):
    checkpoint=open_checkpoint(args.model)
    try:
        payload={"base":checkpoint.fingerprint,"placements":[placement(checkpoint,size) for size in (512,4096,8192,16384)],
                 "scope":"exact native tensor lengths; cache geometry excludes activation workspace and Metal pools"}
        args.report.write_text(json.dumps(payload,indent=2)+"\n")
    finally:
        if close:=getattr(checkpoint,"close",None):
            close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("report",type=Path)
    run(cli.parse_args())
