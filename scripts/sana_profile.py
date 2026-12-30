#!/usr/bin/env python
"""AREX-C's calibration on SANA, step by step as in its official scripts (github.com/glasgow233/AREX @ 1024112), on the
synthetic template prompts and with the moments of the self-samples (scripts/self_sample.py, scripts/fit_gaussian.py):

  alpha    scripts/sana/sana_moments.py, part B: least squares of mu_p - m1 on x1_hat(t_0) - m1 over the prompts 512 to
           1023, with mu_p the mean of the self-samples of prompt p, x_t0 = (1 - t_0) x0 at the first node t_0 of the
           factory grid, the noise of batches of 32 seeded with 77 + (index of the batch's first prompt), the
           transformer in fp32.
  profile  scripts/sana/arex_sana.py, --phi: RMS of the residual per eigendirection along 50 Euler steps of the guided
           field from t = 0, uniform in t, the first evaluation at t = 0.01, over the prompts 512 to 1535, the noise of
           batches of 25 seeded with 9000 + (index of the batch's first sample).

GC uses the same alpha for its center (--center alpha); neither uses an MJHQ prompt.

  python scripts/sana_profile.py --model sana-600m-512 --prompts data/sana/templates --cfg 4.5 --cfg-channels 0 \\
      --stats stats/sana_self_full.pt --out profiles/full/sana.pt"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import arex, cli, schedules, utils  # noqa: E402
from gcgg.guidance import Guided  # noqa: E402


def fit_alpha(field, mu_p, m1, prompts, t0, shape, device, batch=32, seed=77):
    """field(labels) -> den(y, s).  Returns alpha and the values on the two halves of the prompts."""
    ab, aa = [], []
    for i0 in range(prompts[0], prompts[-1] + 1, batch):
        labels = torch.arange(i0, min(i0 + batch, prompts[-1] + 1), device=device)
        x0 = torch.randn(len(labels), int(torch.tensor(shape).prod()), device=device, dtype=torch.float32,
                         generator=torch.Generator(device).manual_seed(seed + i0)).to(torch.float64)
        xt = (1 - t0) * x0
        a = field(labels)(xt / t0, (1 - t0) / t0) - m1       # x1_hat(t_0) - m1
        b = mu_p[labels].to(torch.float64) - m1
        ab.append((a * b).sum(1))
        aa.append((a * a).sum(1))
    ab, aa = torch.cat(ab), torch.cat(aa)
    h = len(ab) // 2
    return tuple(float(ab[k].sum() / aa[k].sum()) for k in (slice(None), slice(0, h), slice(h, None)))


def measure_phi(field, G, m1, alpha, prompts, shape, device, steps=50, batch=250, seed=9000, block=25, t_min=0.01):
    """The profile (u, phi) of the official script; `batch` (a multiple of 25) only sets the size of the network calls."""
    sur = arex.Surrogate(G)
    ug = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32)[:-1].clamp_min(t_min)
    h = 1.0 / steps
    n = len(prompts)
    acc = torch.zeros(steps, G.m, dtype=torch.float64, device=device)
    for i0 in range(0, n, batch):
        i1 = min(i0 + batch, n)
        x = torch.cat([torch.randn(min(block, n - j), *shape, device=device, dtype=torch.float32,
                                   generator=torch.Generator(device).manual_seed(seed + j))
                       for j in range(i0, i1, block)]).reshape(i1 - i0, -1).to(torch.float64)
        vel = arex.velocity_from_denoiser(field(torch.as_tensor(prompts[i0:i1], device=device)))
        me = None
        for j in range(steps):
            u = float(ug[j])
            v = vel(x, u)
            if me is None:
                me = G.fwd(m1 + alpha * ((x + (1 - u) * v) - m1))
            acc[j] += (G.fwd(v) - sur.vG(u, G.fwd(x), me)).pow(2).sum(0)
            x = x + h * v
        utils.log(f"profile: {i1}/{n} prompts")
    return ug, (acc / n).sqrt().float().cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p, nfe_required=False)
    p.add_argument("--alpha-prompts", default="512-1023")
    p.add_argument("--phi-prompts", default="512-1535")
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--out", required=True)
    p.set_defaults(nfe=1, solver="arex", arex_center="alpha")
    a = p.parse_args()
    if a.batch % 25:
        raise SystemExit("--batch must be a multiple of 25")
    utils.setup_torch()
    device = utils.pick_device(0)
    a.profile = ""
    method = cli.method_from_args(a)
    model, G, _, _, _ = cli.load_from_args(a, device)
    if G is None or G.class_means is None:
        raise SystemExit("--stats of self-samples (per-prompt means and within-prompt covariance) is required")
    m1 = G.mean.to(torch.float64)

    def field(labels):
        return Guided(model, labels, method.terms)

    t0 = 1.0 / (1.0 + schedules.make(model.default_grid, 20, model.grid_defaults)[0])
    with model.network_dtype(torch.float32):
        alpha, lo, hi = fit_alpha(field, G.class_means, m1, utils.parse_range(a.alpha_prompts), t0, model.shape, device)
    utils.log(f"alpha = {alpha:.4f} (halves of the prompts: {lo:.4f}, {hi:.4f})")
    ug, phi = measure_phi(field, G, m1, alpha, utils.parse_range(a.phi_prompts), model.shape, device, batch=a.batch)
    nrm = phi.norm(dim=1)
    utils.log(f"||phi|| at u = 0.01 / 0.5 / 0.98: {nrm[0]:.2f} / {nrm[len(nrm) // 2]:.2f} / {nrm[-1]:.2f}")
    utils.torch_save_atomic({"u": ug, "phi": phi, "n": len(utils.parse_range(a.phi_prompts)), "steps": len(ug), "t0": t0,
                             "alpha": alpha, "alpha_halves": (lo, hi), "center_mode": "alpha", "gauss": a.gauss,
                             "rank": a.rank, "cond": True, "model": model.name,
                             "terms": [repr(t) for t in method.terms]}, a.out)
    utils.log(f"-> {a.out}")


if __name__ == "__main__":
    main()
