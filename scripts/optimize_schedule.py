#!/usr/bin/env python
"""Gaussian-optimised time steps (the baseline of Hurault et al., 2026): choose the parameters (c, beta) of their
schedule family by minimising the exact Frechet distance that the solver reaches on the Gaussian model of the data.

With the Wiener denoiser every solver of solvers.py is linear and acts on each eigendirection by a scalar factor
A_i(lambda_i; grid), obtained by running the solver once on a diagonal Gaussian with y0 = 1 in eigen-coordinates.
For the prior y0 ~ N(0, P^2 I) (P = the model's prior scale at s_0), the output is N(c - Q(A * Q^T c), Q A^2 P^2 Q^T),
so its Frechet distance to N(c, Sigma) is ||A * Q^T c||^2 + sum_i (|A_i| P - sqrt(lambda_i))^2.

  python scripts/optimize_schedule.py --stats stats/cifar10.pt --solver dpmpp2m --nfes 4,5,6,8,10,15,20 \\
      --s-max 80 --s-min 0.002 --prior ve --out schedules/cifar10_dpmpp2m
writes <out>_nfe<k>.json ({'sigmas': [...], 'c', 'beta', 'fd', 'fd_edm', 'fd_logsnr'}) for sample.py --grid list:<json>."""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import gaussian, schedules, solvers, utils  # noqa: E402


def factor(lam, solver, sig, order=0):
    G = gaussian.Diag(torch.zeros(lam.numel()), lam, (lam.numel(),), basis_dtype=torch.float64)
    zero = torch.zeros(1, lam.numel(), dtype=torch.float64)
    den = lambda y, s: G.denoise(y, s, zero)
    opts = {"order": order} if order else {}
    if solver in ("ge", "ge2m"):
        opts.update(gauss=G, center=zero)
    return solvers.run(solver, den, torch.ones(1, lam.numel(), dtype=torch.float64), sig, **opts)[0]


def gaussian_fd(lam, cz, P, A):
    return float(((A * cz) ** 2).sum() + ((A.abs() * P - lam.clamp_min(0).sqrt()) ** 2).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stats", required=True)
    p.add_argument("--solver", required=True)
    p.add_argument("--order", type=int, default=0)
    p.add_argument("--nfes", required=True)
    p.add_argument("--s-max", type=float, default=80.0)
    p.add_argument("--s-min", type=float, default=0.002, help="for the EDM / logSNR comparison grids")
    p.add_argument("--prior", default="ve", choices=["ve", "fm", "vp"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    st = gaussian.load_stats(a.stats)
    lam = st["total"]["lam"].to(torch.float64).clamp_min(0)
    U = st["total"]["U"].to(torch.float64)
    cz = st["mean"].to(torch.float64) @ U                        # data mean in eigen-coordinates
    P = {"ve": a.s_max, "fm": 1 + a.s_max, "vp": math.sqrt(1 + a.s_max ** 2)}[a.prior]
    from scipy.optimize import minimize
    # comparison grids as the sampler builds them (sampling.grid_spec): on EDM models (ve) N intervals to s_min
    ref = {"s_min": a.s_min, "s_max": a.s_max, "rho": 7.0}
    end = "smin" if a.prior == "ve" and a.solver not in ("heun", "cab") else "zero"
    for nfe in [int(v) for v in a.nfes.split(",")]:
        N = solvers.steps_for_nfe(a.solver, nfe)

        def fd_of(sig):
            return gaussian_fd(lam, cz, P, factor(lam, a.solver, sig, a.order))

        def obj(q):
            c, beta = math.exp(q[0]), math.exp(q[1])
            try:
                return fd_of(schedules.hurault(N, c, beta, a.s_max))
            except ValueError:
                return float("inf")
        best = None
        for lc in np.linspace(math.log(1e-5), math.log(10.0), 16):
            for lb in np.linspace(math.log(0.5), math.log(50.0), 16):
                v = obj((lc, lb))
                if best is None or v < best[0]:
                    best = (v, lc, lb)
        r = minimize(obj, x0=np.array(best[1:]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 400})
        c, beta = math.exp(r.x[0]), math.exp(r.x[1])
        sig = schedules.hurault(N, c, beta, a.s_max)
        out = {"sigmas": sig, "c": c, "beta": beta, "fd": float(r.fun), "solver": a.solver, "nfe": nfe,
               "fd_edm": fd_of(schedules.make("edm", N, ref, end=end)),
               "fd_logsnr": fd_of(schedules.make("logsnr", N, ref, end=end)),
               "fd_exact_flow_limit": gaussian_fd(lam, cz, P, torch.sqrt(lam / (lam + a.s_max ** 2)))}
        path = f"{a.out}_nfe{nfe}.json"
        utils.save_json(out, path)
        utils.log(f"NFE {nfe}: c = {c:.4g}, beta = {beta:.3g}, Gaussian FD {out['fd']:.4g} (EDM grid {out['fd_edm']:.4g}, "
                  f"logSNR {out['fd_logsnr']:.4g}, exact {out['fd_exact_flow_limit']:.4g}) -> {path}")


if __name__ == "__main__":
    main()
