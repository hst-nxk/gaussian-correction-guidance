#!/usr/bin/env python
"""Order of GC with the surrogate and with the actual history on a scalar problem with a closed-form solution.

Data variance 1 and mean 0, so D_G(y, s) = y / (1 + s^2), and a constant remainder N = 1: D(y, s) = D_G(y, s) + 1.
The ODE dy/ds = (y - D(y, s)) / s from y(s0) = 0 has the solution
    y(s) = sqrt(1 + s^2) * (asinh(1 / s) - asinh(1 / s0)).
The remainder is constant along the trajectory (nu_1 = 0), yet the Gaussian and the actual flows through an anchor
drift apart at rate N, which is what the actual history misses.  Every solver runs on uniform log-s grids from s0 to
s1 (float64) with the implementation of gcgg.solvers (warm-up and lower-order final steps included).

  python scripts/gc_history_scalar.py --out results/gc_history_scalar.json
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import gaussian, solvers, utils  # noqa: E402


def exact(s, s0):
    return math.sqrt(1 + s * s) * (math.asinh(1 / s) - math.asinh(1 / s0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--s0", type=float, default=2.0)
    p.add_argument("--s1", type=float, default=0.5)
    p.add_argument("--solvers", default="ddim,dpmpp2m,dpmpp3m,deis,ipndm")
    p.add_argument("--steps", default="20,40,80,160,320,640,1280")
    p.add_argument("--out", default="results/gc_history_scalar.json")
    a = p.parse_args()
    G = gaussian.from_moments(torch.zeros(1, dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64), (1,),
                              basis_dtype=torch.float64)
    c = torch.zeros(1, 1, dtype=torch.float64)
    den = lambda y, s: y / (1 + float(s) ** 2) + 1.0
    y0 = torch.zeros(1, 1, dtype=torch.float64)
    ref = exact(a.s1, a.s0)
    steps = [int(v) for v in a.steps.split(",")]
    rows = []
    for name in a.solvers.split(","):
        res = {"solver": name, "N": steps, "err": {}, "order": {}}
        for var in ("base", "surrogate", "actual"):
            errs = []
            for N in steps:
                sig = torch.exp(torch.linspace(math.log(a.s0), math.log(a.s1), N + 1, dtype=torch.float64)).tolist()
                gc = None if var == "base" else solvers.GC(G, c, history=var)
                out = solvers.run(name, den, y0, sig, gc=gc)
                errs.append(abs(float(out[0, 0]) - ref))
            res["err"][var] = errs
            le = np.log(np.maximum(errs, 1e-300))
            res["order"][var] = [float((le[i] - le[i + 1]) / math.log(steps[i + 1] / steps[i])) for i in range(len(steps) - 1)]
        rows.append(res)
        print(name)
        for var in ("base", "surrogate", "actual"):
            print(f"  {var:9s} err " + " ".join(f"{e:.3e}" for e in res["err"][var]) +
                  "  | order " + " ".join(f"{o:.2f}" for o in res["order"][var]), flush=True)
    utils.save_json({"rows": rows, "args": vars(a)}, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
