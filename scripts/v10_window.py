"""Inspect native production or run an explicitly approved local Qwen4 window."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from scripts.guard_experiment import over_budget, sample, stop_owned, swap_mib


def command(*args):
    return subprocess.check_output(args, text=True, timeout=5).strip()


def status():
    try:
        with urlopen("http://127.0.0.1:8768/status", timeout=3) as response:
            payload = json.load(response)
    except URLError:
        return None
    if not payload.get("ready"):
        return None
    if payload.get("parameters_billion") != 27:
        raise RuntimeError("Unexpected service on the production port")
    return payload


def listener():
    result = subprocess.run(["/usr/sbin/lsof", "-tiTCP:8768", "-sTCP:LISTEN"], text=True,
                            capture_output=True, timeout=4)
    if result.returncode not in (0, 1):
        raise RuntimeError("Could not inspect service listener")
    pids = {int(word) for word in result.stdout.split()}
    if not pids:
        return None
    pid, = pids
    return pid


def files(root):
    launcher = (root / "bin/start-chat").resolve(strict=True)
    pointer = (root / "model27-current").resolve(strict=True)
    return {"launcher":str(launcher),"launcher_sha256":sha256(launcher.read_bytes()).hexdigest(),
            "weights":str(pointer),"config_sha256":sha256((pointer/"config.json").read_bytes()).hexdigest(),
            "index_sha256":sha256((pointer/"model.safetensors.index.json").read_bytes()).hexdigest()}


def inspect(root):
    fingerprint = files(root)
    pid = listener()
    if pid is None:
        raise RuntimeError("The live listener required for the rollback snapshot is missing")
    ppid = int(command("/bin/ps","-p",str(pid),"-o","ppid="))
    parent = command("/bin/ps","-ww","-p",str(ppid),"-o","command=")
    executable = command("/bin/ps","-p",str(pid),"-o","comm=")
    launcher_matches = fingerprint["launcher"] in parent.split()
    if not launcher_matches and "bin/start-chat" in parent.split():
        proc_cwd = command("/usr/sbin/lsof", "-a", "-p", str(ppid), "-d", "cwd", "-Fn").splitlines()
        launcher_matches = f"n{root / 'app'}" in proc_cwd
    if not launcher_matches or executable != str(root/"venv/bin/python"):
        raise RuntimeError("The listener and its parent do not match the reviewed native launcher")
    ready = status()
    if not ready:
        raise RuntimeError("Production stopped responding before the window")
    return {"files":fingerprint,"parent_pid":ppid,"listener_pid":pid,"status":ready}


def wait_for(predicate, seconds, check_interrupted=None):
    end = monotonic()+seconds
    while monotonic()<end:
        if check_interrupted is not None:
            check_interrupted()
        if result := predicate():
            return result
        sleep(.5)
    raise TimeoutError("Service state did not reach the expected condition")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def terminate(pid, sig=signal.SIGTERM):
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass


def original_stopped(observed):
    return not alive(observed["parent_pid"]) and not alive(observed["listener_pid"])


def established(pid):
    result = subprocess.run(["/usr/sbin/lsof", "-a", "-p", str(pid), "-iTCP:8768"],
                            capture_output=True, timeout=4)
    if result.returncode not in (0, 1):
        raise RuntimeError("Unable to check production connections")
    return any(b"TCP " in line and b"(LISTEN)" not in line for line in result.stdout.splitlines())


def group_rss(pgid):
    rows = command("/bin/ps", "-axo", "pgid=,rss=").splitlines()
    return sum(int(rss) for pg, rss in (row.split() for row in rows) if int(pg) == pgid) / 1024


def watch_probe(process, args, swap_before, check_interrupted):
    deadline = monotonic() + args.timeout
    while monotonic() < deadline:
        check_interrupted()
        try:
            return process.wait(timeout=min(.5, max(0, deadline - monotonic())))
        except subprocess.TimeoutExpired:
            measurement = sample(process.pid, swap_before)
            if measurement:
                measurement["rss_mib"] = group_rss(process.pid)
            if measurement and over_budget(measurement, args.rss_mib, args.swap_mib):
                print(json.dumps({"probe_resource_limit": measurement}), flush=True)
                return 1
    raise TimeoutError("The isolated Qwen4 probe exceeded its time budget")


def stop_group(process):
    stop_owned(process)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    wait_for(lambda: group_rss(process.pid) == 0, 10)


def window(args, observed):
    approved = json.loads(args.approved_snapshot.read_text())
    if observed != approved:
        raise RuntimeError("Production no longer matches the snapshot approved for this window")
    if not args.probe:
        raise ValueError("Supply the local benchmark command in argv form")
    log = os.open(args.restore_log, os.O_APPEND|os.O_CREAT|os.O_WRONLY,0o600)
    process = None
    attempted = False
    drained = False
    terminated_by = None

    def stop_signal(sig, _):
        nonlocal terminated_by
        terminated_by = sig

    def check_interrupted():
        if terminated_by is not None:
            raise InterruptedError(f"Maintenance terminated by signal {terminated_by}")

    managed_signals = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)
    for sig in managed_signals:
        signal.signal(sig, stop_signal if sig != signal.SIGHUP else signal.SIG_IGN)
    try:
        if inspect(args.root) != approved:
            raise RuntimeError("Production identity changed immediately before stopping")
        check_interrupted()
        idle_cpu = command("/bin/ps", "-p", str(observed["listener_pid"]), "-o", "time=")
        for _ in range(3):
            if established(observed["listener_pid"]):
                raise RuntimeError("Active production connections. Maintenance was not started.")
            sleep(.5)
        if idle_cpu != command("/bin/ps", "-p", str(observed["listener_pid"]), "-o", "time="):
            raise RuntimeError("Production CPU time advanced during the idle check")
        attempted = True
        # Stop the verified restart wrapper before signalling its model process.
        terminate(observed["parent_pid"], signal.SIGKILL)
        if listener() == observed["listener_pid"]:
            terminate(observed["listener_pid"])
            try:
                wait_for(lambda: listener() != observed["listener_pid"], 5, check_interrupted)
            except TimeoutError:
                if listener() == observed["listener_pid"]:
                    terminate(observed["listener_pid"], signal.SIGKILL)
        wait_for(lambda: listener() is None and original_stopped(observed), 20, check_interrupted)
        drained = True
        swap_before = swap_mib()
        wait_for(lambda: not over_budget(sample(os.getpid(), swap_before), args.rss_mib, args.swap_mib),
                 100, check_interrupted)
        check_interrupted()
        commands = [args.probe]
        if "--then" in args.probe:
            index = args.probe.index("--then")
            commands = [args.probe[:index], args.probe[index + 1:]]
        for number, stage in enumerate(commands):
            if number:
                wait_for(lambda: not over_budget(sample(os.getpid(), swap_before), args.rss_mib, args.swap_mib),
                         90, check_interrupted)
            process = subprocess.Popen(stage, start_new_session=True)
            result = watch_probe(process, args, swap_before, check_interrupted)
            stop_group(process)
            print(json.dumps({"stage": number, "exit": result}), flush=True)
        return result
    finally:
        for sig in managed_signals:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if process:
                stop_group(process)
        finally:
            try:
                if attempted:
                    restore(args, observed, log, drained)
            finally:
                os.close(log)


def restore(args, observed, log, drained):
    if files(args.root) != observed["files"]:
        raise RuntimeError("Production files changed. Verify the pinned launcher and checkpoint before recovery.")
    if not drained and listener() is None:
        wait_for(lambda: original_stopped(observed), 20)
    if listener() is None:
        subprocess.Popen([observed["files"]["launcher"]], cwd=args.root, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, start_new_session=True)
    wait_for(status,150)
    verified = inspect(args.root)
    if verified["files"] != observed["files"]:
        raise RuntimeError("Recovered service files differ from the approved snapshot")
    print(json.dumps({"restored": verified["status"], "listener_pid": verified["listener_pid"]},
                     ensure_ascii=False), flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=lambda path: Path(path).resolve())
    cli.add_argument("--approved-snapshot",type=Path)
    cli.add_argument("--restore-log",type=Path,default=Path("vindex-restoration.log"))
    cli.add_argument("--timeout",type=int,default=1800)
    cli.add_argument("--rss-mib", type=int, default=30000)
    cli.add_argument("--swap-mib", type=int, default=128)
    cli.add_argument("--probe",nargs=argparse.REMAINDER)
    args=cli.parse_args()
    if args.timeout <= 0 or args.rss_mib <= 0 or args.swap_mib < 0:
        cli.error("Timeout and RSS budget must be positive, and swap allowance must be nonnegative")
    state=inspect(args.root)
    if args.approved_snapshot is None:
        print(json.dumps(state,ensure_ascii=False,indent=2))
    else:
        raise SystemExit(window(args,state))
