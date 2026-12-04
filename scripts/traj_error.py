#!/usr/bin/env python
"""Integration error of a sampler against a fine-grid solution of the same probability-flow ODE.

FID mixes integration error with the bias of the network and of guidance: a few-step sampler can reach a lower FID
than the converged ODE (AREX authors' rebuttal, SiT with strong CFG).  This script measures the integration error
alone: for the same initial noise (seeds) and labels, it compares the end point of a method with the end point of
a reference solver on a fine grid of the same ODE (same model, same guidance terms, no GC).

  # reference (once per model; cached): DPM-Solver++(3M) at 500 NFE, and at 250 NFE to estimate its own error
  python scripts/traj_error.py --model edm-cifar10-uncond-vp --stats stats/cifar10.pt --solver dpmpp2m --nfe 5 \\
      --seeds 2000000-2001999 --ref-cache profiles/full/traj_ref_uvp.pt --out runs/full/traj/uvp/dpmpp2m_nfe5.json
  ... --gc        (the same with GC)

Output json: per-sample RMS error over coordinates (model space: pixels in [-1, 1], or latents), its mean, standard
error and median, the relative error |y - y_ref| / |y_ref|, and the error of the reference itself (fine vs half
grid), which bounds the resolution of the measurement.
"""
import argparse
import dataclasses
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli, utils  # noqa: E402
from gcgg.sampling import Sampler  # noqa: E402


def endpoints(sampler, seeds, batch):
    out = []
    for i in range(0, len(seeds), batch):
        y, _, _ = sampler.sample(seeds[i:i + batch])
        out.append(y.to(torch.float64).cpu())
    return torch.cat(out)


def reference_method(method, solver, nfe):
    """The base ODE of `method` (same guidance terms and centers) on a fine grid, without any correction."""
    return dataclasses.replace(method, solver=solver, nfe=nfe, gc=False, gc_final=False, grid="", order=0,
                               teleport=0.0, prior="model", grid_end="auto")


def stats(err):
    n = err.numel()
    return {"mean": float(err.mean()), "se": float(err.std() / math.sqrt(n)) if n > 1 else 0.0,
            "median": float(err.median()), "n": n}


def spectrum(G, y, yref, nbins=8):
    """Error and variance by principal direction of the data, in nbins equal-count bins of the eigen-index (largest
    eigenvalue first): mean squared error per coordinate, and Var(sampler) / Var(reference) of the end points."""
    mu = G.mean.to(torch.float64).reshape(1, -1).cpu()
    z = G.fwd((y - mu).to(G.device)).to(torch.float64).cpu()
    zr = G.fwd((yref - mu).to(G.device)).to(torch.float64).cpu()
    lam = G.lam.to(torch.float64).cpu()
    m = z.shape[1]
    out = []
    for b in range(nbins):
        sl = slice(b * m // nbins, (b + 1) * m // nbins)
        out.append({"lam_hi": float(lam[sl][0]), "lam_lo": float(lam[sl][-1]),
                    "mse": float((z[:, sl] - zr[:, sl]).pow(2).mean()),
                    "var_ratio": float(z[:, sl].var(0).sum() / zr[:, sl].var(0).sum().clamp_min(1e-30)),
                    "ref_var_over_lam": float(zr[:, sl].var(0).sum() / lam[sl].clamp_min(0).sum().clamp_min(1e-30))})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    o = p.add_argument_group("run")
    o.add_argument("--seeds", default="2000000-2001999", help="disjoint from the FID and selection seeds")
    o.add_argument("--batch", type=int, default=250)
    o.add_argument("--ref-solver", default="dpmpp3m")
    o.add_argument("--ref-nfe", type=int, default=500)
    o.add_argument("--ref-cache", required=True, help="end points of the reference (written if missing)")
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
    if method.teleport or method.prior != "model":
        raise ValueError("trajectory error needs the method to start from the model's prior at s_max")
    model, G, gnet, profile, alpha = cli.load_from_args(a, device)

    ref_key = {"model": model.name, "seeds": a.seeds, "solver": a.ref_solver, "nfe": a.ref_nfe,
               "terms": [repr(t) for t in method.terms], "center": method.center, "labels": a.labels}
    ref = None
    if os.path.isfile(a.ref_cache):
        ref = torch.load(a.ref_cache, map_location="cpu", weights_only=False)
        if ref["key"] != ref_key:
            raise ValueError(f"{a.ref_cache} was computed for {ref['key']}, not {ref_key}")
    else:
        rm = reference_method(method, a.ref_solver, a.ref_nfe)
        rh = reference_method(method, a.ref_solver, a.ref_nfe // 2)
        fine = endpoints(Sampler(model, rm, G, gnet, a.labels), seeds, a.batch)
        half = endpoints(Sampler(model, rh, G, gnet, a.labels), seeds, a.batch)
        floor = (half - fine).pow(2).mean(1).sqrt()
        ref = {"key": ref_key, "y": fine, "floor": stats(floor)}
        os.makedirs(os.path.dirname(a.ref_cache) or ".", exist_ok=True)
        torch.save(ref, a.ref_cache)
        utils.log(f"reference {a.ref_solver} at {a.ref_nfe} NFE: half-grid RMS difference {ref['floor']['mean']:.3e}")

    sampler = Sampler(model, method, G, gnet, a.labels, profile, alpha)
    y = endpoints(sampler, seeds, a.batch)
    d = y - ref["y"]
    rms = d.pow(2).mean(1).sqrt()
    rel = d.norm(dim=1) / ref["y"].norm(dim=1).clamp_min(1e-30)
    res = {"tag": method.tag(), "gc": method.gc, "nfe": method.nfe, "model": model.name, "rms": stats(rms),
           "rel": stats(rel), "ref": {k: ref_key[k] for k in ("solver", "nfe")}, "ref_floor": ref["floor"],
           "rms_q": {q: float(rms.quantile(q)) for q in (0.9, 0.99)}, "args": vars(a)}
    if G is not None and hasattr(G, "fwd"):
        res["spectrum"] = spectrum(G, y, ref["y"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{method.tag()} gc={method.gc} nfe={method.nfe}: RMS error {res['rms']['mean']:.4e} "
          f"+- {res['rms']['se']:.1e} (reference floor {ref['floor']['mean']:.1e})")


if __name__ == "__main__":
    main()
