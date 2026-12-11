#!/usr/bin/env python
"""Run a file of shell commands as single-GPU jobs, in parallel over the GPUs (one job per GPU at a time).

  python scripts/run_queue.py logs/cifar10_edm.jobs --logs logs/cifar10_edm            # all visible GPUs
  python scripts/run_queue.py jobs.txt --gpus 0,1,2,3 --per-gpu 2

One command per line ('#' comments and blank lines are skipped).  Each job runs under bash with
CUDA_VISIBLE_DEVICES set to its GPU; its output goes to <logs>/<line>.log.  The sampling and evaluation scripts skip
finished work (--skip-existing, metrics.json), so a job file can be rerun after an interruption; a job that fails with CUDA out of
memory (another user on the GPU) is rerun after --oom-wait seconds, up to --oom-retries times.  Exit status 1 if a
job failed; the failed jobs are listed at the end and in <logs>/failed.txt."""
import argparse
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor


BASH = shutil.which("bash") or "bash"


def visible_gpus():
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [g for g in env.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        n = sum(1 for line in out.splitlines() if line.startswith("GPU "))
    except (OSError, subprocess.CalledProcessError):
        n = 0
    return [str(i) for i in range(n)] or ["0"]


def out_of_memory(log):
    """The last attempt in the log ended in a CUDA out-of-memory error."""
    with open(log, errors="replace") as fh:
        text = fh.read()
    last = text.rsplit("# CUDA out of memory (GPU shared?): retry", 1)[-1]
    return "CUDA out of memory" in last or "OutOfMemoryError" in last


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs")
    p.add_argument("--gpus", default="", help="comma list of GPU ids (default: all visible)")
    p.add_argument("--per-gpu", type=int, default=1, help="concurrent jobs per GPU")
    p.add_argument("--logs", default="", help="log directory (default: <jobs file without extension>)")
    p.add_argument("--dry", action="store_true", help="print the jobs only")
    p.add_argument("--oom-retries", type=int, default=int(os.environ.get("OOM_RETRIES", 6)),
                   help="reruns of a job that failed with CUDA out of memory (a GPU shared with other users)")
    p.add_argument("--oom-wait", type=float, default=float(os.environ.get("OOM_WAIT", 900)),
                   help="seconds to wait before such a rerun")
    a = p.parse_args()

    with open(a.jobs) as f:
        jobs = [(i, line.strip()) for i, line in enumerate(f, 1) if line.strip() and not line.lstrip().startswith("#")]
    if a.dry:
        for i, cmd in jobs:
            print(f"{i}: {cmd}")
        return
    gpus = [g for g in a.gpus.split(",") if g] if a.gpus else visible_gpus()
    logs = a.logs or os.path.splitext(a.jobs)[0]
    os.makedirs(logs, exist_ok=True)
    slots = queue.Queue()
    for _ in range(a.per_gpu):
        for g in gpus:
            slots.put(g)
    lock = threading.Lock()
    failed, done = [], [0]
    t_start = time.time()
    print(f"{len(jobs)} jobs on GPUs {','.join(gpus)} (x{a.per_gpu}); logs in {logs}", flush=True)

    def work(job):
        i, cmd = job
        g = slots.get()
        try:
            log = os.path.join(logs, f"{i:04d}.log")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
            # 'python' in a job is the interpreter running the queue (conda environments, non-login shells)
            env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
            t0 = time.time()
            with open(log, "w") as fh:
                fh.write(f"# gpu {g}\n{cmd}\n\n")
            for attempt in range(a.oom_retries + 1):
                with open(log, "a") as fh:
                    if attempt:
                        fh.write(f"\n# CUDA out of memory (GPU shared?): retry {attempt}/{a.oom_retries}\n\n")
                    fh.flush()
                    r = subprocess.run([BASH, "-c", cmd], stdout=fh, stderr=subprocess.STDOUT, env=env)
                if r.returncode == 0 or attempt == a.oom_retries or not out_of_memory(log):
                    break
                with lock:
                    print(f"job {i}: CUDA out of memory, retry in {a.oom_wait:.0f}s", flush=True)
                time.sleep(a.oom_wait)
            with lock:
                done[0] += 1
                status = "ok  " if r.returncode == 0 else "FAIL"
                print(f"[{done[0]}/{len(jobs)} {status}] gpu {g} {time.time() - t0:6.0f}s  job {i}: {cmd[:160]}",
                      flush=True)
                if r.returncode != 0:
                    failed.append((i, cmd, log))
        finally:
            slots.put(g)

    with ThreadPoolExecutor(max_workers=len(gpus) * a.per_gpu) as ex:
        list(ex.map(work, jobs))
    print(f"finished in {(time.time() - t_start) / 3600:.2f} h; {len(failed)} failed", flush=True)
    with open(os.path.join(logs, "failed.txt"), "w") as fh:
        for i, cmd, log in sorted(failed):
            fh.write(f"{i}\t{log}\t{cmd}\n")
            print(f"  failed job {i} (log {log})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
