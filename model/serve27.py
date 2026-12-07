"""Read-only tensor bridge for a pinned local model over an authenticated SSH stream."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from model.stream27 import Checkpoint


def serve(path):
    checkpoint=Checkpoint(path)
    output=sys.stdout.buffer
    output.write(json.dumps(checkpoint.export_metadata(),separators=(",",":")).encode()+b"\n")
    output.flush()
    for line in sys.stdin.buffer:
        request=json.loads(line)
        name=request["tensor"]
        rows=request.get("rows")
        if not name.startswith("language_model.") or name not in checkpoint.table:
            raise ValueError("Requested tensor is outside the pinned text model")
        if rows is not None:
            size=checkpoint.table[name][2][0]
            if not name.startswith("language_model.model.embed_tokens.") or not 1<=len(rows)<=25000:
                raise ValueError("Row slices are only available for the input embeddings")
            if any(type(i) is not int or not 0<=i<size for i in rows):
                raise ValueError("Invalid embedding row index")
        path,start,shape,dtype,size=checkpoint.table[name]
        if rows is None:
            output.write(json.dumps({"shape":shape,"dtype":dtype,"bytes":size},separators=(",",":")).encode()+b"\n")
            with path.open("rb",buffering=0) as source:
                fcntl.fcntl(source.fileno(),fcntl.F_NOCACHE,1)
                for offset in range(0,size,4*1024**2):
                    length=min(4*1024**2,size-offset)
                    data=os.pread(source.fileno(),length,start+offset)
                    if len(data)!=length:
                        raise OSError(f"Incomplete tensor {name}")
                    output.write(data)
        else:
            shape,dtype,data=checkpoint.read_raw(name,rows)
            output.write(json.dumps({"shape":shape,"dtype":dtype,"bytes":len(data)},separators=(",",":")).encode()+b"\n")
            output.write(data)
        output.flush()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("checkpoint",type=Path)
    serve(cli.parse_args().checkpoint)
