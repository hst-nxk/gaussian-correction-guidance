#!/usr/bin/env python
"""Gaussian mixtures with exact denoisers: error of the solvers with and without GC as the non-Gaussian remainder
N = D - D_G grows (Prop. A.1).  CPU, float64.

Family: two components with means +- delta * e1 (plus a random rotation) and a shared anisotropic covariance in d
dimensions; delta = 0 is a Gaussian (N = 0).  The Gaussian model is the moment-matched Gaussian of the mixture.
For each delta, solver, NFE and GC on/off: RMS over samples of the global error against a reference solution
(DPM-Solver++(3M) with 4000 log-uniform steps), and the remainder statistics along the exact trajectories:
nu0 = sup ||N||, nu1 = sup ||dN/dtau|| (tau = log s), with the bound of Prop. A.1(ii) without its e^{LT} factor.

  python scripts/gmm_gc_error.py --out results/gmm_gc_error.json"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import gaussian, schedules, solvers, utils  # noqa: E402
from gcgg.models.toy import GaussianMixture  # noqa: E402


def make_mixture(d, delta, seed=0, spread=(1e-3, 1.0)):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    lam = torch.logspace(math.log10(spread[0]), math.log10(spread[1]), d, dtype=torch.float64)
    C = (Q * lam) @ Q.T
    e = Q[:, -1]                                            # the separation is along the top direction
    means = torch.stack([delta * e, -delta * e])
    return GaussianMixture([0.5, 0.5], means, torch.stack([C, C]))


def remainder_stats(gmm, G, center, y0, sig_ref):
    """nu0, nu1 of N(y(tau), tau) along a fine exact trajectory (DPM++3M on sig_ref)."""
    y = y0.clone()
    Ns, taus = [], []
    hist = []
    for k in range(len(sig_ref) - 2):                       # stop before the final step to s = 0
        s = sig_ref[k]
        D = gmm.denoise(y, s)
        Ns.append((D - G.denoise(y, s, center)).norm(dim=1))
        taus.append(math.log(s))
        hist = (hist + [(s, D)])[-3:]
        sn = sig_ref[k + 1]
        p = min(3, len(hist))
        h = math.log(s / sn)
        hs = [math.log(hist[-2 - j][0] / hist[-1 - j][0]) for j in range(p - 1)]
        cf = solvers._dpmpp_coefs(p, h, hs)
        y = (sn / s) * y + sum(cj * hist[-1 - j][1] for j, cj in enumerate(cf))
    Nn = torch.stack(Ns)                                    # (K, B)
    dN = (Nn[1:] - Nn[:-1]).abs() / torch.tensor(np.abs(np.diff(taus)))[:, None]
    return float(Nn.max()), float(dN.max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--deltas", default="0,0.05,0.1,0.2,0.4,0.8,1.6")
    p.add_argument("--solvers", default="ddim,dpmpp2m,dpmpp3m,unipc,heun,deis,ipndm")
    p.add_argument("--nfes", default="5,10,20,40")
    p.add_argument("--s-max", type=float, default=80.0)
    p.add_argument("--s-min", type=float, default=0.002)
    p.add_argument("--out", default="results/gmm_gc_error.json")
    a = p.parse_args()
    torch.manual_seed(0)
    res = []
    # every grid ends at s_min and returns the state there, as in the main protocol (no final step to 0, which GC
    # leaves to the base solver: there iPNDM extrapolates while the other solvers return D(y, s_min))
    sig_ref = schedules.logsnr(4000, a.s_min, a.s_max)[:-1]
    for delta in [float(v) for v in a.deltas.split(",")]:
        gmm = make_mixture(a.d, delta)
        mu, cov = gmm.moments()
        G = gaussian.from_moments(mu, cov, (a.d,), basis_dtype=torch.float64)
        center = mu.expand(a.n, a.d)
        g = torch.Generator().manual_seed(1)
        y0 = gmm.sample_data(a.n, generator=g) + a.s_max * torch.randn(a.n, a.d, generator=g, dtype=torch.float64)
        ref = solvers.dpmpp(gmm.denoise, y0, sig_ref, order=3)
        nu0, nu1 = remainder_stats(gmm, G, center, y0, sig_ref)
        for name in a.solvers.split(","):
            for nfe in [int(v) for v in a.nfes.split(",")]:
                # N steps from s_max to s_min; Heun spends two evaluations per step (even budgets: 5 -> 4 NFE)
                N = nfe // 2 if name == "heun" else solvers.steps_for_nfe(name, nfe)
                sig = schedules.edm(N + 1, a.s_min, a.s_max)[:-1]
                used = 2 * N if name == "heun" else solvers.nfe_of(name, N)
                row = {"delta": delta, "solver": name, "nfe": used, "nu0": nu0, "nu1": nu1}
                for gc in (False, True):
                    out = solvers.run(name, gmm.denoise, y0, sig, gc=solvers.GC(G, center) if gc else None)
                    row["err_gc" if gc else "err"] = float(((out - ref) ** 2).sum(1).mean().sqrt())
                T = math.log(a.s_max / sig[-1])
                h = max(math.log(sig[k] / sig[k + 1]) for k in range(len(sig) - 1))
                row["bound_wo_exp"] = 0.5 * h * T * (nu1 + (1 + 1.5 * h) * nu0)
                res.append(row)
                print(f"delta {delta:5.2f} {name:9s} NFE {row['nfe']:3d}: err {row['err']:.3e}  GC {row['err_gc']:.3e}  "
                      f"(nu0 {nu0:.2e}, nu1 {nu1:.2e})", flush=True)
    utils.save_json({"rows": res, "args": vars(a)}, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
