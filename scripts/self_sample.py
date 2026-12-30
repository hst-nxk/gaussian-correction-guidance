#!/usr/bin/env python
"""Model self-samples in model space (latents for SiT), for moments of the guided model's terminal distribution.

AREX-C targets the terminal distribution of the guided model, and the revised AREX paper (ICLR 2027 rebuttal) uses
moments estimated from self-samples as its canonical choice on SiT: 25 samples per class at the published CFG scale,
pooled mean, class means and the average within-class covariance.  This script draws those samples with a converged
solver; scripts/fit_gaussian.py --latents fits the Gaussian models from them.

  python scripts/self_sample.py --model sit-xl2-256 --cfg 1.5 --solver dpmpp3m --nfe 50 --per-class 25 \\
      --out stats/sit_self_cfg1.5_latents.pt
  python scripts/fit_gaussian.py --latents stats/sit_self_cfg1.5_latents.pt --out stats/in256_self_cfg1.5.pt

Seeds seed0 .. seed0 + K * per_class - 1 with balanced labels (seed mod K) give per_class samples of every class;
they are disjoint from the FID (0 ..) and selection (1000000 ..) seeds.  The progress is saved every 20 batches in
OUT.part; after an interruption the same command continues from there.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli, utils  # noqa: E402
from gcgg.sampling import Sampler  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    p.add_argument("--per-class", type=int, default=25)
    p.add_argument("--seed0", type=int, default=3_000_000)
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.labels != "balanced":
        raise SystemExit("self-samples need balanced labels (seed mod K)")
    device = utils.pick_device(0)
    utils.setup_torch()
    method = cli.method_from_args(a)
    if method.gc:
        raise SystemExit("self-samples are drawn without GC")
    model, G, gnet, profile, alpha = cli.load_from_args(a, device)
    K = model.num_classes or 1
    seeds = list(range(a.seed0, a.seed0 + K * a.per_class))
    sampler = Sampler(model, method, G, gnet, a.labels, profile, alpha)
    meta = {"shape": tuple(model.shape), "model": model.name, "method": method.tag(), "seeds": (seeds[0], seeds[-1]),
            "num_classes": model.num_classes}
    xs, labs, done, part = [], [], 0, a.out + ".part"
    if os.path.exists(part):
        old = torch.load(part, map_location="cpu", weights_only=False)
        if all(old[k] == v for k, v in meta.items()):
            xs, labs, done = [old["x"]], [old["labels"]], len(old["x"])
            utils.log(f"{part}: continuing after {done} self-samples")
    for i in range(done, len(seeds), a.batch):
        y, lab, _ = sampler.sample(seeds[i:i + a.batch])
        if not torch.isfinite(y).all():
            raise FloatingPointError(f"non-finite samples in the batch starting at seed {seeds[i]}")
        xs.append(y.float().cpu())
        labs.append(lab.cpu() if lab is not None else torch.zeros(len(y), dtype=torch.long))
        if (i // a.batch) % 10 == 0:
            utils.log(f"{min(i + a.batch, len(seeds))}/{len(seeds)} self-samples")
        if (i // a.batch) % 20 == 19:
            utils.torch_save_atomic({"x": torch.cat(xs), "labels": torch.cat(labs), **meta}, part)
    utils.torch_save_atomic({"x": torch.cat(xs), "labels": torch.cat(labs), **meta}, a.out)
    if os.path.exists(part):
        os.remove(part)
    utils.log(f"{len(seeds)} self-samples of {model.name} ({method.tag()}) -> {a.out}")


if __name__ == "__main__":
    main()
