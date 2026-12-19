#!/usr/bin/env python
"""Convergence order of GC with the surrogate history (the method) and with the actual history (ablation), on
Gaussian mixtures with exact denoisers (CPU, float64).

For the mixture family of gmm_gc_error.py (two components at +- delta along the top principal direction; delta = 0 is
a Gaussian), every solver runs on uniform logSNR grids from s_max to s_min (no step to 0) at increasing N, with and
without GC, and is compared with DPM-Solver++(3M) on --ref-steps steps (16000).  The observed order is the slope of log(error)
against log(h) between consecutive N, and its least-squares fit over the finest grids.

The actual-history variant evaluates the Gaussian solver at the actual earlier states y_j instead of the exact
Gaussian flow through the anchor y_k.  Its correction differs from the method's by sum_{j>=1} c_{k,j} g(s_{k-j})
(y~_{k-j} - y_{k-j}); the history weights c_{k,j} are O(h) and the gap between the Gaussian and the actual flows over
j steps is O(h nu_0), so the local error gains an O(h^2 nu_0) term and the global order drops to 1 for p >= 2.

  python scripts/gc_history_order.py --out results/gc_history_order.json
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gcgg import gaussian, schedules, solvers, utils  # noqa: E402
from gmm_gc_error import make_mixture  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--deltas", default="0,0.4,0.8,1.6")
    p.add_argument("--solvers", default="ddim,dpmpp2m,dpmpp3m,deis,ipndm")
    p.add_argument("--steps", default="10,20,40,80,160,320,640,1280")
    p.add_argument("--ref-steps", type=int, default=16000, help="DPM-Solver++(3M) steps of the reference solve")
    p.add_argument("--fit-last", type=int, default=3, help="number of finest grids in the least-squares slope")
    p.add_argument("--s-max", type=float, default=80.0)
    p.add_argument("--s-min", type=float, default=0.002)
    p.add_argument("--out", default="results/gc_history_order.json")
    a = p.parse_args()
    torch.manual_seed(0)
    steps = [int(v) for v in a.steps.split(",")]
    sig_ref = schedules.logsnr(a.ref_steps, a.s_min, a.s_max)[:-1]
    rows = []
    for delta in [float(v) for v in a.deltas.split(",")]:
        gmm = make_mixture(a.d, delta)
        mu, cov = gmm.moments()
        G = gaussian.from_moments(mu, cov, (a.d,), basis_dtype=torch.float64)
        c = mu.expand(a.n, a.d)
        g = torch.Generator().manual_seed(1)
        y0 = gmm.sample_data(a.n, generator=g) + a.s_max * torch.randn(a.n, a.d, generator=g, dtype=torch.float64)
        ref = solvers.dpmpp(gmm.denoise, y0, sig_ref, order=3)
        for name in a.solvers.split(","):
            res = {"delta": delta, "solver": name, "N": steps, "h": [], "err": {}}
            for var in ("base", "surrogate", "actual"):
                errs = []
                for N in steps:
                    sig = schedules.logsnr(N + 1, a.s_min, a.s_max)[:-1]
                    gc = None if var == "base" else solvers.GC(G, c, history=var)
                    out = solvers.run(name, gmm.denoise, y0, sig, gc=gc)
                    errs.append(float(((out - ref) ** 2).sum(1).mean().sqrt()))
                res["err"][var] = errs
            res["h"] = [math.log(a.s_max / a.s_min) / N for N in steps]
            lh = np.log(res["h"])
            res["slope"], res["order_fit"] = {}, {}
            for var, e in res["err"].items():
                le = np.log(np.maximum(e, 1e-300))
                res["slope"][var] = [float((le[i + 1] - le[i]) / (lh[i + 1] - lh[i])) for i in range(len(e) - 1)]
                k = a.fit_last + 1
                res["order_fit"][var] = float(np.polyfit(lh[-k:], le[-k:], 1)[0])
            rows.append(res)
            print(f"delta {delta:4.2f} {name:8s} " + "  ".join(
                f"{v}: order {res['order_fit'][v]:5.2f} err@N={steps[-1]} {res['err'][v][-1]:.2e}"
                for v in ("base", "surrogate", "actual")), flush=True)
    utils.save_json({"rows": rows, "args": vars(a)}, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
