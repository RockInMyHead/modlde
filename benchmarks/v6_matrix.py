"""Run the same open question across pinned legacy and trained 27B variants."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


VARIANTS = {
    "A0": ("legacy", "base"),
    "A1": ("legacy", "lora"),
    "A2": ("legacy", "recurrent"),
    "A5.1-v4": ("legacy", "reasoning"),
    "A6-v4": ("legacy", "additive"),
    "A9-v4": ("legacy", "cross"),
    "A3": ("trained", "lora"),
    "A4": ("trained", "recurrent"),
    "A6-d1": ("trained", "additive"),
}


def store(path,value):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    temporary.replace(path)


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    payload=args.holdout.read_bytes()
    cases={row["prefix"]:row for row in json.loads(payload)["cases"]}
    chosen=args.cases or list(cases)
    if any(key not in cases for key in chosen):
        raise ValueError("An open-test case is missing from the pinned input")
    if len(set(chosen))!=len(chosen) or len(set(args.variants))!=len(args.variants):
        raise ValueError("A case or variant was requested twice")
    adapters={"legacy":args.legacy,"trained":args.trained}
    weights={}
    for label in args.variants:
        adapter,arm=VARIANTS[label]
        if arm=="base":
            weights[label]={}
            continue
        directory=adapters[adapter]
        report=json.loads((directory/"result.json").read_text())
        expected=report["arms"][arm]["selected_sha256"]
        if sha256((directory/arm/"weights.safetensors").read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Model {label} differs from its manifest")
        weights[label]={arm:expected}
    fingerprint=sha256(payload).hexdigest()
    target=sha256((args.model/"config.json").read_bytes()+(args.model/"model.safetensors.index.json").read_bytes()).hexdigest()
    ledger_path=args.output/"matrix.json"
    plan={"holdout_sha256":fingerprint,"base_fingerprint":target,"adapter_sha256":weights,
          "max_tokens":args.max_tokens,"cases":chosen,"variants":args.variants,
          "greedy":True,"scope":"open legal generation; independent case is the unit of comparison"}
    ledger=json.loads(ledger_path.read_text()) if ledger_path.is_file() else {"plan":plan,"runs":{}}
    if ledger["plan"]!=plan:
        raise ValueError("The experiment directory belongs to another open-test plan")
    for case in chosen:
        for label in args.variants:
            key=f"{case}:{label}"
            previous=ledger["runs"].get(key)
            if previous and previous["state"]=="complete":
                path=Path(previous["output"])
                if sha256(path.read_bytes()).hexdigest()!=previous["sha256"]:
                    raise ValueError(f"The completed trajectory {key} has changed")
                continue
            attempt=previous["attempt"]+1 if previous else 1
            path=(args.output/f"{case}-{label}-{attempt}.json").resolve()
            log=path.with_suffix(".log")
            source,arm=VARIANTS[label]
            command=[sys.executable,"-Bu","-m","benchmarks.v5_decode",str(args.model),str(adapters[source]),str(args.holdout),str(path),
                     "--case",case,"--arms",arm,"--arm-tag",f".{label}","--max-tokens",str(args.max_tokens),
                     "--cache",str(args.cache),"--cache-mib","0","--diagnostics"]
            if previous and Path(previous["output"]).is_file():
                command.extend(("--prefix",previous["output"]))
            ledger["runs"][key]={"state":"running","attempt":attempt,"output":str(path),"log":str(log)}
            store(ledger_path,ledger)
            with log.open("wb") as stream:
                outcome=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=False)
            receipt=ledger["runs"][key]
            if outcome.returncode or not path.is_file():
                receipt.update(state="stopped",exit_code=outcome.returncode)
                store(ledger_path,ledger)
                raise SystemExit(f"Stopped at {case} {label}. The saved trajectory is available for exact recovery.")
            result=json.loads(path.read_text())
            identity=result["identity"]
            if (result.get("state")!="complete" or identity["holdout_sha256"]!=fingerprint
                    or identity["target"]!=target or identity["adapter_sha256"]!=weights[label]):
                raise ValueError("Missing complete trajectory for the pinned case")
            receipt.update(state="complete",sha256=sha256(path.read_bytes()).hexdigest(),
                           adapter_sha256=result["identity"]["adapter_sha256"],elapsed_seconds=result["elapsed_seconds"],
                           finish=result["responses"][0]["finish"],tokens=len(result["responses"][0]["token_ids"]))
            store(ledger_path,ledger)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("model","legacy","trained","cache","holdout","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--cases",nargs="+")
    cli.add_argument("--variants",nargs="+",choices=tuple(VARIANTS),default=tuple(VARIANTS))
    cli.add_argument("--max-tokens",type=int,choices=(512,1024),default=512)
    run(cli.parse_args())
