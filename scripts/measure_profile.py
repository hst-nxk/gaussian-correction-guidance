#!/usr/bin/env python
"""AREX residual profile: RMS over samples of the residual r_j(u) = Q^T v(x, u) - v_G(u, Q^T x) per eigendirection,
along guided Euler trajectories (50 uniform steps in t from the first grid time to 1; 2048 samples), as in the
official measure_phi.  With --fit-alpha it first fits the AREX-C calibration alpha (one sample per class, least
squares of mu_c - m1 on x1_hat(t_0) - m1, as in sit_moments.py).

  python scripts/measure_profile.py --model cfm-cifar10-otcfm --stats stats/cifar10.pt --out profiles/otcfm.pt
  python scripts/measure_profile.py --model sit-xl2-256 --stats stats/in256_latents.pt --cfg 1.5 \\
      --arex-center alpha --fit-alpha --out profiles/sit_cfg1.5.pt

The guidance options are those of the sampler that will use the profile (the profile depends on the field)."""
import argparse
import dataclasses
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import arex, cli, utils  # noqa: E402
from gcgg.guidance import Guided  # noqa: E402
from gcgg.sampling import build_grid, make_centers  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p, nfe_required=False)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed0", type=int, default=23_000_000, help="seeds seed0 .. seed0 + n - 1")
    p.add_argument("--fit-alpha", action="store_true")
    p.set_defaults(nfe=50, solver="arex")
    a = p.parse_args()
    utils.setup_torch()
    device = utils.pick_device(0)
    a.profile = ""
    method = cli.method_from_args(a)
    model, G, gnet, _, _ = cli.load_from_args(a, device)
    if G is None:
        raise SystemExit("--stats is required")
    # first grid level of the sampler (teleport aware); it does not depend on the number of steps
    sig0 = build_grid(model, dataclasses.replace(method, nfe=4))[0]
    m1 = G.mean.to(torch.float64)
    K = model.num_classes
    alpha = None
    if a.fit_alpha:
        if not K or G.class_means is None:
            raise SystemExit("--fit-alpha needs a class-conditional model and class means")
        A_, B_ = [], []
        g = torch.Generator(device).manual_seed(77)
        for c0 in range(0, K, a.batch):
            lab = torch.arange(c0, min(c0 + a.batch, K), device=device)
            xi = torch.randn(len(lab), G.d, device=device, generator=g, dtype=torch.float64)
            den = Guided(model, lab, method.terms, G, make_centers(G, lab, len(lab), "class"), gnet)
            y0 = sig0 * xi                                  # x_t0 = (1 - t0) x0 as in sit_moments.py
            A_.append(den(y0, sig0) - m1)                   # x1_hat(t0) - m1
            B_.append(G.class_means[lab].to(torch.float64) - m1)
        A_, B_ = torch.cat(A_), torch.cat(B_)
        alpha = float((A_ * B_).sum() / (A_ ** 2).sum())
        half = K // 2
        lo = float((A_[:half] * B_[:half]).sum() / (A_[:half] ** 2).sum())
        hi = float((A_[half:] * B_[half:]).sum() / (A_[half:] ** 2).sum())
        utils.log(f"alpha = {alpha:.4f} (classes < {half}: {lo:.4f}, >= {half}: {hi:.4f})")

    def batches():
        for i0 in range(0, a.n, a.batch):
            seeds = list(range(a.seed0 + i0, a.seed0 + min(i0 + a.batch, a.n)))
            rnd = utils.StackedRandomGenerator(device, seeds)
            xi = rnd.randn([len(seeds), *model.shape], device=device).reshape(len(seeds), -1).to(torch.float64)
            lab = (torch.arange(i0, i0 + len(seeds), device=device) * 7919) % K if K else None
            centers = make_centers(G, lab, len(seeds), method.center, next((t.w for t in method.terms if t.kind == "cfg"), 0.0))
            den = Guided(model, lab, method.terms, G, centers, gnet)
            y0 = model.prior_scale(sig0) * xi
            yield den, y0, (centers if a.arex_center == "fixed" else None)

    prof = arex.measure_profile(batches(), sig0, G, steps=a.steps, center_mode=a.arex_center, m1=m1, alpha=alpha)
    prof.update({"alpha": alpha, "center_mode": a.arex_center, "gauss": a.gauss, "rank": a.rank,
                 "cond": G.class_means is not None, "model": model.name, "terms": [repr(t) for t in method.terms],
                 "sig0": sig0})
    nrm = prof["phi"].norm(dim=1)
    utils.log(f"profile ||phi(u)|| at u = {prof['u'][0]:.4f} / middle / last: {float(nrm[0]):.3g} / "
              f"{float(nrm[len(nrm) // 2]):.3g} / {float(nrm[-1]):.3g}")
    utils.torch_save_atomic(prof, a.out)
    utils.log(f"-> {a.out}")


if __name__ == "__main__":
    main()
