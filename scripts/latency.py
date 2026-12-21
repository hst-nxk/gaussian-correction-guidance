#!/usr/bin/env python
"""End-to-end sampling latency and peak memory at several batch sizes (reviewer question: cost at small batches).

For each batch size, after warm-up, every repeat draws a fresh batch of seeds and is timed twice with CUDA
synchronisation at both ends:
  * latency pass: sampler.sample() without inner timers, then model.decode() (the VAE on SiT) -> end-to-end latency;
  * split pass:   a synchronised timer around every network call -> network time and solver time (sample - network),
                  i.e. the cost of the solver itself and of GC.
The medians over the repeats go to one JSON line per batch size in --out (appended).  The GPU is shared, so the
state of the GPU (utilisation, memory in use, other compute processes) before the run is stored as well; a busy GPU
makes the numbers unreliable.  No images, no metrics.

Examples
  python scripts/latency.py --model edm2-img64-s --stats stats/img64.pt --solver dpmpp2m --gc --nfe 10 \\
      --batches 1,16,250 --out results/latency_full.jsonl --name img64/dpmpp2m+gc
  python scripts/latency.py --summarize results/latency_full.jsonl
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli, utils  # noqa: E402
from gcgg.sampling import Sampler  # noqa: E402


def gpu_state(index):
    """Utilisation, memory in use and number of compute processes on the GPU, from nvidia-smi (best effort)."""
    out = {}
    try:
        q = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        name, util, used, total = [v.strip() for v in q.strip().split(",")]
        out.update(gpu=name, util_pct=float(util), mem_used_mb=float(used), mem_total_mb=float(total))
        p = subprocess.run(["nvidia-smi", f"--id={index}", "--query-compute-apps=pid",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        out["compute_procs"] = len([v for v in p.split("\n") if v.strip()])
    except Exception as e:                                   # noqa: BLE001 (diagnostics only)
        out["error"] = repr(e)
    return out


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return r, time.perf_counter() - t0


def measure(sampler, model, batch, repeats, warmup, seed0):
    lat, dec, net, smp = [], [], [], []
    torch.cuda.reset_peak_memory_stats()
    nxt = seed0
    for i in range(warmup + repeats):
        seeds = list(range(nxt, nxt + batch))
        nxt += batch
        (y, _, nfe), t_s = timed(lambda: sampler.sample(seeds))
        _, t_d = timed(lambda: model.decode(y))
        timer = utils.Timer(sync=True)
        _, t_s2 = timed(lambda: sampler.sample(seeds, timer))
        if i >= warmup:
            lat.append(t_s + t_d)
            dec.append(t_d)
            smp.append(t_s2)
            net.append(timer.total.get("network", 0.0))
    med = lambda v: float(np.median(v)) * 1000.0           # noqa: E731
    solver = [s - n for s, n in zip(smp, net)]
    return {
        "batch": batch, "repeats": repeats, "nfe": int(nfe),
        "latency_ms": med(lat), "latency_ms_p10": float(np.percentile(lat, 10)) * 1000.0,
        "latency_ms_p90": float(np.percentile(lat, 90)) * 1000.0,
        "ms_per_sample": med(lat) / batch, "decode_ms": med(dec),
        "split_sample_ms": med(smp), "network_ms": med(net), "solver_ms": med(solver),
        "solver_frac": float(np.median([s / max(t, 1e-12) for s, t in zip(solver, smp)])),
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
    }


def summarize(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    hdr = ["name", "batch", "nfe", "latency_ms", "ms_per_sample", "network_ms", "solver_ms", "solver_frac",
           "decode_ms", "peak_mem_gb", "busy"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        g = r.get("gpu_before", {})
        busy = "yes" if g.get("compute_procs", 0) > 1 or g.get("util_pct", 0) > 5 else ""
        vals = [r["name"], r["batch"], r["nfe"], f"{r['latency_ms']:.1f}", f"{r['ms_per_sample']:.2f}",
                f"{r['network_ms']:.1f}", f"{r['solver_ms']:.2f}", f"{100 * r['solver_frac']:.1f}%",
                f"{r['decode_ms']:.1f}", f"{r['peak_mem_gb']:.2f}", busy]
        print("| " + " | ".join(str(v) for v in vals) + " |")


def main():
    if "--summarize" in sys.argv:
        summarize(sys.argv[sys.argv.index("--summarize") + 1])
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    o = p.add_argument_group("latency")
    o.add_argument("--batches", default="1,16,250")
    o.add_argument("--repeats", type=int, default=0, help="timed batches per size (0: about 2000 samples, 5 to 20)")
    o.add_argument("--warmup", type=int, default=2)
    o.add_argument("--seed0", type=int, default=3_000_000, help="first seed (disjoint from evaluation and selection)")
    o.add_argument("--name", default="", help="row label in the summary (default: model/method tag)")
    o.add_argument("--out", required=True, help="JSON lines file, appended")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("latency needs a CUDA GPU")

    device = utils.pick_device(0)
    utils.setup_torch()
    before = gpu_state(torch.cuda.current_device())
    method = cli.method_from_args(a)
    model, G, gnet, profile, alpha = cli.load_from_args(a, device)
    sampler = Sampler(model, method, G, gnet, a.labels, profile, alpha)
    name = a.name or f"{model.name}/{method.tag()}"
    utils.log(f"{name} | grid {['%.4g' % s for s in sampler.sig]} | GPU before: {before}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    seed = a.seed0
    for b in [int(v) for v in a.batches.split(",") if v.strip()]:
        reps = a.repeats or max(5, min(20, math.ceil(2000 / b)))
        r = measure(sampler, model, b, reps, a.warmup, seed)
        seed += (a.warmup + reps) * b
        r.update(name=name, model=model.name, tag=method.tag(), gpu_before=before,
                 gpu_after=gpu_state(torch.cuda.current_device()), torch=torch.__version__)
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        utils.log(f"{name} batch {b}: {r['latency_ms']:.1f} ms ({r['ms_per_sample']:.2f} ms/sample), network "
                  f"{r['network_ms']:.1f} ms, solver {r['solver_ms']:.2f} ms ({100 * r['solver_frac']:.1f}%), "
                  f"decode {r['decode_ms']:.1f} ms, peak {r['peak_mem_gb']:.2f} GB")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
