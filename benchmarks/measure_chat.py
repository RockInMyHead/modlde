"""Measure the existing local chat on fixed public-document workloads."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
from time import monotonic
from urllib.request import Request, urlopen
from uuid import uuid4

from mlx_lm.utils import load_tokenizer


def get_json(url):
    with urlopen(url,timeout=5) as response:
        return json.load(response)


def mem_free():
    report=subprocess.check_output(["/usr/bin/memory_pressure","-Q"],text=True)
    return int(re.search(r"free percentage:\s*(\d+)%",report)[1])


def samples(outputs,key):
    values=sorted(row[key] for row in outputs if isinstance(row.get(key),(int,float)))
    return {f"p{p}": values[max(0,math.ceil(p*len(values)/100)-1)] if values else None for p in (50,95,99)}


def measure(args):
    addresses=f"http://127.0.0.1:{args.port}"
    state=get_json(addresses+"/status")
    if not state["ready"]:
        raise RuntimeError("Chat is not ready")
    tokenizer=load_tokenizer(args.model,{"trust_remote_code":False})
    material=[]
    seen=set()
    for line in args.data.read_text().splitlines():
        row=json.loads(line)
        if row["document_id"] in seen:
            continue
        seen.add(row["document_id"])
        material.append(f"{row['title']}\n{row['context']}")
    corpus="\n\n".join(material)
    token_ids=tokenizer.encode(corpus,add_special_tokens=False)
    all_rows=[]
    requested=args.lengths
    for target in requested:
        # Keep room for the template, selected answer length and model headroom.
        if target+2048>state["context_tokens"] or target>len(token_ids):
            all_rows.append({"target_tokens":target,"skipped":"context or corpus boundary"})
            continue
        if mem_free()<args.min_free:
            all_rows.append({"target_tokens":target,"skipped":"memory guard"})
            break
        for trial in range(1,args.repetitions+1):
            # Fresh session for each trial, with different excerpts to limit prefix reuse.
            offset=(trial-1)*127
            source=tokenizer.decode(token_ids[offset:offset+target])
            actual=len(tokenizer.encode(source,add_special_tokens=False))
            body=json.dumps({
                "question":"Назови первые две темы текста и перескажи основное правило каждого фрагмента своими словами. Ответь кратко.",
                "document":source,"history":[],"limit":512,"auto_web":False,"think":False,
            },ensure_ascii=False).encode()
            request=Request(addresses+"/chat/stream",data=body,headers={
                "Content-Type":"application/json","X-Vindex-Session":uuid4().hex,
            })
            started=monotonic()
            with urlopen(request,timeout=180) as response:
                stream=[json.loads(line) for line in response if line.strip()]
            result=stream[-1]["result"]
            row={"target_tokens":target,"document_tokens":actual,"trial":trial,
                 "wall_seconds":round(monotonic()-started,3),"server_seconds":result.get("seconds"),
                 "ttft_seconds":result.get("ttft"),"output_tps":result.get("tps"),"output_tokens":result.get("tokens"),
                 "generated":result.get("generated"),"memory_free_after":mem_free(),
                 "finish":result.get("finish_reason"),"error":result.get("error")}
            print(json.dumps(row,ensure_ascii=False),flush=True)
            all_rows.append(row)
    result={"runtime":state,"measurement":"warmed server, fresh sessions; nominal length counts source only",
            "results":all_rows,"summary":{}}
    for target in requested:
        rows=[row for row in all_rows if row["target_tokens"]==target and row.get("generated")]
        result["summary"][str(target)]={"n":len(rows),"ttft":samples(rows,"ttft_seconds"),"wall":samples(rows,"wall_seconds"),
                                         "generation_tps": samples(rows,"output_tps")}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"production-latency.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    keys=list(dict.fromkeys(key for row in all_rows for key in row))
    with (args.output/"production-latency.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--port",type=int,default=8768)
    cli.add_argument("--lengths",nargs="+",type=int,default=[1024,4096,8192,16384,32768,65536,76288])
    cli.add_argument("--repetitions",type=int,default=2)
    cli.add_argument("--min-free",type=int,default=30)
    measure(cli.parse_args())
