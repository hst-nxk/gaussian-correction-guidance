#!/usr/bin/env python
"""Toy for the late-step failure of GC (protocol/15, /16): a Gaussian mixture with an image-like power-law spectrum
whose low-variance directions are the most non-Gaussian (clustered), as edges and textures are in images.  CPU, float64.

Data: K components; along eigen-direction i (variance lam_i ~ i^-alpha), a fraction beta_i of the variance is between
components (cluster means) and 1 - beta_i within them, with beta_i growing from beta_lo (top directions, near
Gaussian) to beta_hi (bottom directions, clustered).  The Gaussian model is the moment-matched Gaussian.

For each solver, NFE and GC threshold S (GC only on steps ending at s >= S; S = 0 is the paper's GC, S = inf the
base solver): RMS error against a fine reference, and Var(sampler)/Var(reference) in 4 eigen-bins.  Also prints the
per-direction switch scale s*_i = sqrt(within-variance_i), below which D departs from D_G along direction i.

  python scripts/gmm_gc_smin.py --out results/gmm_gc_smin.json
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import gaussian, schedules, solvers, utils  # noqa: E402
from gcgg.models.toy import GaussianMixture  # noqa: E402


def make_mixture(d, K, alpha, beta_lo, beta_hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    i = torch.arange(1, d + 1, dtype=torch.float64)
    lam = i ** (-alpha)
    beta = beta_lo + (beta_hi - beta_lo) * (i - 1) / (d - 1)
    # cluster means: +-sqrt(beta lam) per direction (balanced signs), so the between variance is exactly beta lam
    signs = torch.where(torch.rand(K, d, generator=g) < 0.5, -1.0, 1.0).to(torch.float64)
    signs = signs - signs.mean(0, keepdim=True)
    signs = signs / signs.pow(2).mean(0, keepdim=True).sqrt()
    z_means = signs * (beta * lam).sqrt()
    within = (1 - beta) * lam
    means = z_means @ Q.T
    C = (Q * within) @ Q.T
    return GaussianMixture(torch.full((K,), 1.0 / K), means, C.expand(K, d, d).clone()), Q, lam, within


def make_gsm(d, K, alpha, kurt_spread, seed=0):
    """Gaussian scale mixture, zero means: component k scales direction i by v_k^{t_i} (normalised to mean 1), with
    t_i from 0 (top, Gaussian) to 1 (bottom, heavy-tailed: sparse like image high frequencies)."""
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    i = torch.arange(1, d + 1, dtype=torch.float64)
    lam = i ** (-alpha)
    t = (i - 1) / (d - 1)
    v = torch.logspace(-kurt_spread, kurt_spread, K, dtype=torch.float64)       # (K,)
    sc = v[:, None] ** t[None, :]
    sc = sc / sc.mean(0, keepdim=True)                                           # (K, d), mean 1 per direction
    covs = torch.stack([(Q * (lam * sc[k])) @ Q.T for k in range(K)])
    within = lam * sc.min(0).values
    return GaussianMixture(torch.full((K,), 1.0 / K), torch.zeros(K, d, dtype=torch.float64), covs), Q, lam, within


def bins(z, zr, nb=4):
    m = z.shape[1]
    return [float(z[:, b * m // nb:(b + 1) * m // nb].var(0).sum() / zr[:, b * m // nb:(b + 1) * m // nb].var(0).sum())
            for b in range(nb)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--K", type=int, default=64)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--beta-lo", type=float, default=0.2)
    p.add_argument("--beta-hi", type=float, default=0.97)
    p.add_argument("--family", default="cluster", choices=["cluster", "gsm"])
    p.add_argument("--kurt-spread", type=float, default=1.5, help="gsm: log10 range of the component scales")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--solvers", default="dpmpp2m,ipndm,unipc,dpmpp3m,deis")
    p.add_argument("--nfes", default="5,10")
    p.add_argument("--smins", default="0,0.003,0.01,0.03,0.1,0.3,1,inf")
    p.add_argument("--s-max", type=float, default=80.0)
    p.add_argument("--s-min", type=float, default=0.002)
    p.add_argument("--out", default="results/gmm_gc_smin.json")
    a = p.parse_args()
    if a.family == "gsm":
        gmm, Q, lam, within = make_gsm(a.d, a.K, a.alpha, a.kurt_spread)
    else:
        gmm, Q, lam, within = make_mixture(a.d, a.K, a.alpha, a.beta_lo, a.beta_hi)
    mu, cov = gmm.moments()
    G = gaussian.from_moments(mu, cov, (a.d,), basis_dtype=torch.float64)
    center = mu.expand(a.n, a.d)
    g = torch.Generator().manual_seed(1)
    y0 = gmm.sample_data(a.n, generator=g) + a.s_max * torch.randn(a.n, a.d, generator=g, dtype=torch.float64)
    ref = solvers.dpmpp(gmm.denoise, y0, schedules.logsnr(2000, a.s_min, a.s_max), order=3)
    zr = (ref - mu) @ G.U.to(torch.float64)            # G's basis, largest eigenvalue first
    sw = within.sqrt()
    print(f"switch scales sqrt(within): top {sw[0]:.3f}  mid {sw[a.d // 2]:.3f}  bottom {sw[-1]:.4f}  "
          f"(sqrt(lam): {lam[0].sqrt():.3f} .. {lam[-1].sqrt():.4f})")
    rows = []
    for name in a.solvers.split(","):
        for nfe in [int(v) for v in a.nfes.split(",")]:
            N = solvers.steps_for_nfe(name, nfe)
            sig = schedules.edm(N, a.s_min, a.s_max)
            line = []
            for S in [float(v) for v in a.smins.split(",")]:
                gc = None if math.isinf(S) else solvers.GC(G, center, s_min=S)
                out = solvers.run(name, gmm.denoise, y0, sig, gc=gc)
                err = float((out - ref).pow(2).mean(1).sqrt().mean())
                vr = bins((out - mu) @ G.U.to(torch.float64), zr)
                rows.append({"solver": name, "nfe": nfe, "S": S, "err": err, "var_ratio": vr})
                line.append(f"S={S:<6g} err {err:.4f} var " + " ".join(f"{v:.2f}" for v in vr))
            print(f"--- {name} NFE {nfe}  (grid {', '.join(f'{s:.3g}' for s in sig[1:-1])})")
            print("\n".join("   " + l for l in line), flush=True)
    utils.save_json({"rows": rows, "args": vars(a), "switch": sw.tolist(), "lam": lam.tolist()}, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
