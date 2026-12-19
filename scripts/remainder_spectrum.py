#!/usr/bin/env python
"""Per-step spectral diagnostic of the non-Gaussian remainder N = D_theta - D_G along a sampler's trajectory.

GC removes the solver's error on the Gaussian part exactly; what remains depends on how fast the remainder N changes
from one evaluation to the next (Prop. gc (v)).  This script records, at every denoiser evaluation k of the base
solver (no GC, no guidance), the remainder in the eigenbasis of the data covariance, in nbins equal-count bins of the
eigen-index (largest eigenvalue first), and reports per bin and evaluation (means per coordinate over the seeds):
  e_N    E |P_b N_k|^2                   energy of the remainder
  e_G    E |P_b (D_G,k - c)|^2           energy of the Gaussian part of the denoiser (about the center c)
  e_dN   E |P_b (N_k - N_{k-1})|^2       change of the remainder between consecutive evaluations (k >= 1)
  r_N  = e_N / e_G                       relative size of the remainder
  v_N  = e_dN / e_N,k-1                  relative change of the remainder (the defect GC cannot remove)

  python scripts/remainder_spectrum.py --model edm-cifar10-uncond-vp --stats stats/cifar10.pt --solver dpmpp2m \\
      --nfe 5 --seeds 2000000-2000499 --out runs/full/remainder/uvp/dpmpp2m_nfe5.json
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli, sampling, utils  # noqa: E402


class Recorder:
    """Accumulates the per-bin energies of the remainder at each evaluation index over all batches."""

    def __init__(self, G, nbins):
        self.G = G
        m = G.lam.numel()
        self.edges = [b * m // nbins for b in range(nbins + 1)]
        self.rows = {}           # k -> dict of float64 tensors (nbins,)
        self.prev = None
        self.k = 0
        self.n = 0

    def start_batch(self, n):
        self.prev, self.k = None, 0
        self.n += n

    def binned(self, z):
        return torch.stack([z[:, a:b].pow(2).mean(1).sum() for a, b in zip(self.edges[:-1], self.edges[1:])])

    def add(self, y, s, D, centers):
        G = self.G
        c = centers.to(y.dtype)
        DG = G.denoise(y, s, c)
        zN = G.fwd(D - DG).to(torch.float64)
        zG = G.fwd(DG - c).to(torch.float64)
        r = self.rows.setdefault(self.k, {"s": float(s), "e_N": 0.0, "e_G": 0.0, "e_dN": 0.0, "e_Nprev": 0.0})
        r["e_N"] = r["e_N"] + self.binned(zN).cpu()
        r["e_G"] = r["e_G"] + self.binned(zG).cpu()
        if self.prev is not None:
            r["e_dN"] = r["e_dN"] + self.binned(zN - self.prev).cpu()
            r["e_Nprev"] = r["e_Nprev"] + self.binned(self.prev).cpu()
        self.prev = zN
        self.k += 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    o = p.add_argument_group("run")
    o.add_argument("--seeds", default="2000000-2000499", help="disjoint from the FID and selection seeds")
    o.add_argument("--batch", type=int, default=250)
    o.add_argument("--nbins", type=int, default=8)
    o.add_argument("--out", required=True)
    o.add_argument("--skip-existing", action="store_true")
    a = p.parse_args()
    if a.skip_existing and os.path.isfile(a.out):
        print(f"{a.out} exists, skipping")
        return

    device = utils.pick_device(0)
    utils.setup_torch()
    seeds = utils.parse_range(a.seeds)
    method = cli.method_from_args(a)
    if method.gc or method.terms or method.solver in ("sadrift", "arex", "cas", "addim", "ddim_eta"):
        raise ValueError("the diagnostic runs on a deterministic base solver without GC or guidance")
    model, G, gnet, profile, alpha = cli.load_from_args(a, device)
    if G is None or G.kind != "full":
        raise ValueError("needs the full Gaussian model (--stats, --gauss full): bins assume sorted eigenvalues")
    rec = Recorder(G, a.nbins)

    base = sampling.Guided

    class Recording(base):
        def __call__(self, y, s):
            D = base.__call__(self, y, s)
            rec.add(y, s, D, self.centers)
            return D

    sampling.Guided = Recording
    try:
        sampler = sampling.Sampler(model, method, G, gnet, a.labels, profile, alpha)
        for i in range(0, len(seeds), a.batch):
            sb = seeds[i:i + a.batch]
            rec.start_batch(len(sb))
            sampler.sample(sb)
    finally:
        sampling.Guided = base

    lam = G.lam.to(torch.float64).cpu()
    e = rec.edges
    out = {"model": model.name, "solver": method.solver, "nfe": method.nfe, "tag": method.tag(), "n": rec.n,
           "nbins": a.nbins, "bins": [{"lam_hi": float(lam[x]), "lam_lo": float(lam[y - 1])} for x, y in zip(e[:-1], e[1:])],
           "evals": [], "args": vars(a)}
    for k in sorted(rec.rows):
        r = rec.rows[k]
        eN, eG = r["e_N"] / rec.n, r["e_G"] / rec.n
        row = {"k": k, "s": r["s"], "e_N": eN.tolist(), "e_G": eG.tolist(),
               "r_N": (eN / eG.clamp_min(1e-30)).tolist()}
        if k > 0:
            edN, ep = r["e_dN"] / rec.n, r["e_Nprev"] / rec.n
            row["e_dN"] = edN.tolist()
            row["v_N"] = (edN / ep.clamp_min(1e-30)).tolist()
        out["evals"].append(row)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for row in out["evals"]:
        v = " ".join(f"{x:.2f}" for x in row.get("v_N", []))
        rN = " ".join(f"{x:.2f}" for x in row["r_N"])
        print(f"k={row['k']} s={row['s']:.3g}  r_N [{rN}]  v_N [{v}]")


if __name__ == "__main__":
    main()
