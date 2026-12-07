"""Sample machine-wide GPU load and serving-process CPU during a short trial."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep


def sample(server_pid, elapsed):
    pressure=int(subprocess.check_output(
        ["/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level"],text=True))
    cpu=float(subprocess.check_output(["/bin/ps","-p",server_pid,"-o","%cpu="],text=True).strip())
    gpu=subprocess.check_output(
        ["/usr/sbin/ioreg","-r","-c","AGXAccelerator","-d","1","-l","-w","0"],text=True)
    names=("Device Utilization %","Renderer Utilization %","Tiler Utilization %")
    counts={}
    for name in names:
        values=re.findall(re.escape(name)+r'"?\s*=\s*(\d+)',gpu)
        counts[name]=int(values[0]) if values else None
    return {"seconds":round(elapsed,3),"server_cpu_percent":cpu,"memory_pressure_level":pressure,
            "system_gpu_percentages":counts,
            "swap":subprocess.check_output(["/usr/sbin/sysctl","-n","vm.swapusage"],text=True).strip()}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    cli.add_argument("trial",nargs=argparse.REMAINDER)
    args=cli.parse_args()
    pid=subprocess.check_output(["/usr/sbin/lsof","-tiTCP:8768","-sTCP:LISTEN"],text=True).strip()
    if not pid.isdecimal():
        raise RuntimeError("Need one running chat process")
    pre=sample(pid,0)
    if pre["memory_pressure_level"]!=1:
        raise RuntimeError("System pressure is not normal")
    rows=[pre]
    begin=monotonic()
    with subprocess.Popen([sys.executable,*args.trial]) as process:
        while process.poll() is None:
            row=sample(pid,monotonic()-begin)
            rows.append(row)
            if row["memory_pressure_level"]!=1:
                process.terminate()
                break
            sleep(.8)
        code=process.wait()
    summary={"kind":"machine-wide GPU and serving-process CPU, includes other workload",
             "exit_code":code,"observations":rows}
    args.output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(f"Captured {len(rows)} hardware samples, trial status {code}.")
    sys.exit(code)
