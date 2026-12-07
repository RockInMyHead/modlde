"""Resident native stages and an offset-checked binary boundary between processes."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import select
import struct
import subprocess
import sys
from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.v4_decode import StageReader
from model.stream27 import MIB, load_tokenizer, new_cache, open_checkpoint, step, tensor_array
from model.v4_prompts import prompt_tokens


def read_exact(stream, size, timeout=90):
    deadline = monotonic()+timeout
    result = bytearray()
    while len(result)<size:
        readable,_,_ = select.select([stream],[],[],max(0,deadline-monotonic()))
        if not readable:
            raise TimeoutError("Resident stage stopped responding")
        chunk = os.read(stream.fileno(),min(1024**2,size-len(result)))
        if not chunk:
            raise EOFError("Resident stage closed its pipe")
        result.extend(chunk)
    return bytes(result)


def receive(stream):
    length,=struct.unpack("<I",read_exact(stream,4))
    if not 0<length<=16384:
        raise ValueError("Invalid boundary header length")
    header=json.loads(read_exact(stream,length))
    size=header.get("bytes",0)
    if not 0<=size<=64*MIB:
        raise ValueError("Invalid boundary tensor length")
    return header,read_exact(stream,size) if size else b""


def send(stream, header, data=b""):
    blob=json.dumps(header | {"bytes":len(data)},separators=(",",":")).encode()
    deadline=monotonic()+90
    for payload in (struct.pack("<I",len(blob)),blob,data):
        view=memoryview(payload)
        while view:
            _,writable,_=select.select([],[stream],[],max(0,deadline-monotonic()))
            if not writable:
                raise TimeoutError("Resident stage stopped accepting boundary data")
            try:
                used=os.write(stream.fileno(),view[:65536])
            except BlockingIOError:
                continue
            view=view[used:]


def tensor_wire(value):
    mx.eval(value)
    if value.dtype == mx.bfloat16:
        return "BF16",np.asarray(value.view(mx.uint16)).astype("<u2",copy=False).tobytes()
    if value.dtype == mx.float32:
        return "F32",np.asarray(value).astype("<f4",copy=False).tobytes()
    raise ValueError("Resident stage returned an unsupported dtype")


class Resident:
    def __init__(self, checkpoint, reader, start, end, include_head, budget):
        self.start,self.end=start,end
        self.depth=checkpoint.args.num_hidden_layers
        if not 0<=start<end<=self.depth:
            raise ValueError("Invalid native stage range")
        self.bytes=sum(checkpoint.table[k][-1] for i in range(start,end) for k in checkpoint.groups[i])
        if include_head:
            self.bytes+=checkpoint.bytes_for_prefix("language_model.lm_head.")
        if self.bytes > (budget-256)*MIB:
            raise ValueError("Resident weight plan leaves insufficient headroom")
        self.layers=[reader(i).block(i) for i in range(start,end)]
        self.final=checkpoint.norm_and_head() if include_head else None
        self.hidden=checkpoint.args.hidden_size
        self.budget=budget
        self.session=None
        self.offset=0

    def check_budget(self):
        pressure=int(subprocess.check_output(["/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level"],text=True).strip())
        peak=mx.get_peak_memory()/MIB
        if pressure!=1 or peak>self.budget:
            raise RuntimeError(f"Resident stage memory limit: pressure={pressure}, peak_mib={peak:.1f}")

    def begin(self, name):
        if self.session is not None or not isinstance(name,str) or not name:
            raise ValueError("Close the existing session before opening another")
        self.session=name
        self.offset=0
        self.caches=[new_cache(i) for i in range(self.start,self.end)]

    def advance(self, name, offset, hidden):
        if self.session!=name or offset!=self.offset or hidden.ndim!=3 or hidden.shape[0]!=1 or hidden.shape[2]!=self.hidden:
            raise ValueError("Boundary shape or logical sequence offset disagrees")
        self.offset+=hidden.shape[1]
        for layer,cache in zip(self.layers,self.caches,strict=True):
            hidden=step(layer,hidden,cache)
            mx.eval(hidden,cache.state)
        self.check_budget()
        if self.final is None:
            return hidden
        norm,head=self.final
        return head(norm(hidden[:, -1:])).astype(mx.float32)

    def finish(self,name):
        if name!=self.session or name is None:
            raise ValueError("Unknown resident session")
        self.caches.clear()
        self.session=None
        self.offset=0


def worker(args):
    if args.cpu:
        mx.set_default_device(mx.cpu)
    mx.set_memory_limit(args.budget*MIB)
    mx.set_cache_limit(64*MIB)
    with ExitStack() as stack:
        checkpoint=open_checkpoint(args.model)
        if close:=getattr(checkpoint,"close",None):
            stack.callback(close)
        reader=StageReader(checkpoint,args.cache,0)
        stage=Resident(checkpoint,reader,args.first,args.stop,args.head,args.budget)
        stage.check_budget()
        send(sys.stdout.buffer,{"status":"ready","fingerprint":checkpoint.fingerprint,"range":[stage.start,stage.end],
                               "weight_bytes":stage.bytes,"pid":os.getpid()})
        while True:
            request,data=receive(sys.stdin.buffer)
            op=request["op"]
            if op=="close":
                if stage.session is not None:
                    stage.finish(stage.session)
                send(sys.stdout.buffer,{"status":"closed"})
                return
            if op=="begin":
                stage.begin(request["session"])
            elif op=="finish":
                stage.finish(request["session"])
            elif op=="advance":
                shape=request["shape"]
                if len(shape)!=3 or shape[0]!=1 or not 1<=shape[1]<=args.tokens or shape[2]!=stage.hidden:
                    raise ValueError("Invalid incoming hidden tensor shape")
                if request["dtype"]!="BF16" or 2*shape[1]*stage.hidden!=len(data):
                    raise ValueError("Invalid incoming hidden tensor payload")
                hidden=tensor_array(shape,request["dtype"],data)
                output=stage.advance(request["session"],request["offset"],hidden)
                dtype,payload=tensor_wire(output)
                send(sys.stdout.buffer,{"status":"ok","offset":stage.offset,"dtype":dtype,
                                       "shape":list(output.shape),"peak_mib":mx.get_peak_memory()/MIB,
                                       "resident_process_peak_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/MIB},payload)
                continue
            else:
                raise ValueError("Unknown resident command")
            send(sys.stdout.buffer,{"status":"ok"})


class Link:
    def __init__(self, command):
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0,start_new_session=True)
        os.set_blocking(self.process.stdin.fileno(),False)
        try:
            self.ready,_=receive(self.process.stdout)
        except BaseException:
            self.stop_process()
            raise

    def exchange(self, request,data=b""):
        send(self.process.stdin,request,data)
        return receive(self.process.stdout)

    def advance(self,name,offset,value):
        dtype,data=tensor_wire(value)
        info,output=self.exchange({"op":"advance","session":name,"offset":offset,"shape":list(value.shape),"dtype":dtype},data)
        if info["status"]!="ok" or info["offset"]!=offset+value.shape[1]:
            raise ValueError("Resident stage returned an out-of-order tensor")
        return tensor_array(info["shape"],info["dtype"],output), info

    def stop_process(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    def close(self):
        try:
            if self.process.poll() is None:
                self.exchange({"op":"close"})
                self.process.wait(timeout=5)
        finally:
            self.stop_process()


def audit(args):
    if args.cpu:
        mx.set_default_device(mx.cpu)
    with ExitStack() as stack:
        checkpoint=open_checkpoint(args.model)
        if close:=getattr(checkpoint,"close",None):
            stack.callback(close)
        tok=load_tokenizer(checkpoint.root,{"trust_remote_code":False})
        row,=[r for r in json.loads(args.cases.read_text())["cases"] if r["prefix"]==args.case]
        full_prompt=prompt_tokens(tok,row)
        prompt=full_prompt[-args.prompt_tail:]
        teacher=tok.encode(row["quote"],add_special_tokens=False)[:4]
        reader=StageReader(checkpoint,args.cache,0)
        reference=Resident(checkpoint,reader,0,4,False,2048)
        inputs=[checkpoint.embedding(raw) for raw in [prompt,*([x] for x in teacher)]]
        reference.begin(args.case)
        records=[]
        expected=[]
        offset=0
        for hidden in inputs:
            start=monotonic()
            last=reference.advance(args.case,offset,hidden)[:, -1:]
            dtype,payload=tensor_wire(last)
            expected.append(tensor_array(last.shape,dtype,payload))
            records.append({"offset":offset,"input_tokens":hidden.shape[1],"reference_s":monotonic()-start})
            offset+=hidden.shape[1]
        reference.finish(args.case)
        del reference,last
        mx.clear_cache()
        results=[]
        with ExitStack() as peers:
            links=[]
            for first,end in ((0,2),(2,4)):
                command=[sys.executable,"-Bu","-m","model.native_pipeline_v6","worker",str(args.model),str(args.cache),str(first),str(end)]
                if end==4 and args.stage_head:
                    command+= ["--head"]
                if args.cpu:
                    command += ["--cpu"]
                link=Link(command)
                peers.callback(link.close)
                if link.ready.get("fingerprint")!=checkpoint.fingerprint or link.ready.get("range")!=[first,end]:
                    raise ValueError("Wrong checkpoint or layer range at the local rank")
                link.exchange({"op":"begin","session":args.case})
                links.append(link)
            for hidden,record in zip(inputs,records,strict=True):
                offset=record["offset"]
                start=monotonic()
                bottom,first=links[0].advance(args.case,offset,hidden)
                actual,second=links[1].advance(args.case,offset,bottom)
                dtype,payload=tensor_wire(actual[:, -1:])
                results.append(tensor_array(actual[:, -1:].shape,dtype,payload))
                record.update(split_s=monotonic()-start,wire_bytes=first["bytes"],
                              stage_peak_mib=[first["peak_mib"],second["peak_mib"]],
                              stage_process_peak_mib=[first["resident_process_peak_mib"],second["resident_process_peak_mib"]])
            for link in links:
                link.exchange({"op":"finish","session":args.case})
        norm,head=checkpoint.norm_and_head()
        for a,b,record in zip(expected,results,records,strict=True):
            reference_logits=head(norm(a)).astype(mx.float32)
            split_logits=b if args.stage_head else head(norm(b)).astype(mx.float32)
            record.update(same_logits=bool(mx.array_equal(reference_logits,split_logits).item()),
                          max_logit_delta=mx.max(mx.abs(reference_logits-split_logits)).item(),
                          same_argmax=int(mx.argmax(reference_logits).item())==int(mx.argmax(split_logits).item()))
        args.output.write_text(json.dumps({"scope":"four exact native layers and real projection, two processes on one Mac",
                                           "case":args.case,"prompt_tail_tokens":len(prompt),"full_prompt_tokens":len(full_prompt),
                                           "head_on_second_process":args.stage_head,
                                           "ranks":[link.ready for link in links],"positions":records},indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    modes=cli.add_subparsers(dest="mode",required=True)
    rank=modes.add_parser("worker")
    for key in ("model","cache"):
        rank.add_argument(key,type=Path)
    for key in ("first","stop"):
        rank.add_argument(key,type=int)
    rank.add_argument("--head",action="store_true")
    rank.add_argument("--tokens",type=int,default=2048)
    rank.add_argument("--budget",type=int,default=2048)
    proof=modes.add_parser("audit")
    for key in ("model","cache","cases","output"):
        proof.add_argument(key,type=Path)
    proof.add_argument("--case",required=True)
    proof.add_argument("--prompt-tail",type=int,choices=range(16,2049),default=96)
    proof.add_argument("--stage-head",action="store_true")
    for parser in (rank,proof):
        parser.add_argument("--cpu",action="store_true")
    args=cli.parse_args()
    (worker if args.mode=="worker" else audit)(args)
