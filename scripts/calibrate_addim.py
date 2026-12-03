#!/usr/bin/env python
"""Calibrated x_var(s) for aDDIM (Heek et al., 2024): x_var(s) = eta * E||x - D(x + s eps, s)||^2 / d on training data,
on a log-spaced grid of noise levels (eta = 0.75 as in the paper).  Output json {'s': [...], 'xvar': [...]} for
sample.py --solver addim --addim-xvar <json>.

  python scripts/calibrate_addim.py --model edm-cifar10-uncond-vp --data cifar10:data --out stats/addim_cifar_uvp.json
  python scripts/calibrate_addim.py --model sit-xl2-256 --data folder:$IMAGENET/train --resolution 256 \\
      --latents --out stats/addim_sit.json                 (images are encoded with the SiT VAE)"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli, data, utils  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    p.add_argument("--data", required=True)
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--latents", action="store_true", help="encode the images with the model's VAE (SiT)")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--levels", type=int, default=64)
    p.add_argument("--eta", type=float, default=0.75)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    utils.setup_torch()
    device = utils.pick_device(0)
    model = cli.load_from_args(argparse.Namespace(**{**vars(a), "stats": None, "gnet": None}), device)[0]
    gd = model.grid_defaults
    levels = np.exp(np.linspace(math.log(gd.get("s_max", 80.0)), math.log(gd.get("s_min", 0.002)), a.levels))
    ds = data.open_source(a.data, a.resolution, a.n, a.seed)
    xs, ls = [], []
    for u8, lab in data.loader(ds, a.batch, 4):
        if a.latents:
            xs.append(model.encode(u8).to(torch.float64))
        else:
            xs.append((u8.to(device, torch.float64) / 127.5 - 1).reshape(len(u8), -1))
        ls.append(lab)
    X, L = torch.cat(xs)[:a.n], torch.cat(ls)[:a.n].to(device)
    g = torch.Generator(device).manual_seed(a.seed)
    xvar = []
    for s in levels:
        err, cnt = 0.0, 0
        for i in range(0, len(X), a.batch):
            x = X[i:i + a.batch]
            y = x + float(s) * torch.randn(x.shape, generator=g, device=device, dtype=torch.float64)
            lab = L[i:i + a.batch] if model.num_classes else None
            D = model.denoise(y, float(s), lab)
            err += float(((x - D) ** 2).sum())
            cnt += x.numel()
        xvar.append(a.eta * err / cnt)
        utils.log(f"s = {s:9.4f}: x_var = {xvar[-1]:.4g}")
    utils.save_json({"s": levels.tolist(), "xvar": xvar, "eta": a.eta, "n": len(X), "model": model.name}, a.out)
    utils.log(f"-> {a.out}")


if __name__ == "__main__":
    main()
