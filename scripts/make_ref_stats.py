#!/usr/bin/env python
"""Reference statistics for evaluate.py: {'inception': {mu, sigma}, 'dinov2': {mu, sigma}, 'pool': (n, 2048) fp16}.

Published references are imported as they are and missing parts are computed from a dataset:
  CIFAR-10   python scripts/make_ref_stats.py --from-edm-npz refs/cifar10-32x32.npz --data cifar10:data \\
                 --metrics dinov2 --pool-images 50000 --out refs/cifar10.pt
  ImageNet-64 python scripts/make_ref_stats.py --from-edm2-pkl refs/img64.pkl --data folder:$IMAGENET/train \\
                 --resolution 64 --pool-images 50000 --out refs/img64.pt
  ImageNet-256 python scripts/make_ref_stats.py --from-adm-npz refs/VIRTUAL_imagenet256_labeled.npz \\
                 --data folder:$IMAGENET/train --resolution 256 --metrics dinov2 --max-images 200000 --out refs/in256.pt
The EDM / EDM2 / ADM files hold the Inception statistics of the full training sets (FID protocol of those papers);
the ADM reference batch (10k images) also provides the precision / recall references, as in the ADM evaluator."""
import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import data, metrics, utils  # noqa: E402


@torch.no_grad()
def features_of(ds, dets, batch, workers, max_n=None, pool=False):
    acc = {d.name: metrics.StatsAccumulator(d.dim, d.device) for d in dets}
    pools, n = [], 0
    for x, _ in data.loader(ds, batch, workers):
        for d in dets:
            f = d.features(x)
            acc[d.name].add(f)
            if pool and d.name == "inception":
                pools.append(f.to(torch.float16).cpu())
        n += len(x)
        if n % (batch * 50) < batch:
            print(f"  {n} images", flush=True)
        if max_n and n >= max_n:
            break
    out = {}
    for k, a in acc.items():
        mu, sigma = metrics.mu_sigma(a.n, a.s1.cpu(), a.s2.cpu())
        out[k] = {"mu": mu, "sigma": sigma, "n": a.n}
    if pool:
        out["pool"] = torch.cat(pools)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--from-edm-npz", default="", help="EDM fid-refs npz (mu, sigma)")
    p.add_argument("--from-edm2-pkl", default="", help="EDM2 dataset-refs pkl (fid, fd_dinov2)")
    p.add_argument("--from-adm-npz", default="", help="ADM reference batch (mu, sigma, arr_0)")
    p.add_argument("--data", default="", help="data source (gcgg/data.py) for the missing parts")
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--metrics", default="inception,dinov2", help="statistics to compute from --data if missing")
    p.add_argument("--max-images", type=int, default=None, help="images for the mu / sigma computed from --data")
    p.add_argument("--pool-images", type=int, default=50000, help="random images for the P/R reference (0 = none)")
    p.add_argument("--inception", default="ckpt/inception-2015-12-05.pt")
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    utils.setup_torch()
    device = utils.pick_device(0)
    ref = {}
    if a.from_edm_npz:
        z = np.load(a.from_edm_npz)
        ref["inception"] = {"mu": z["mu"], "sigma": z["sigma"], "source": a.from_edm_npz}
    if a.from_edm2_pkl:
        with open(a.from_edm2_pkl, "rb") as f:
            r = pickle.load(f)
        ref["inception"] = {"mu": r["fid"]["mu"], "sigma": r["fid"]["sigma"], "source": a.from_edm2_pkl}
        ref["dinov2"] = {"mu": r["fd_dinov2"]["mu"], "sigma": r["fd_dinov2"]["sigma"], "source": a.from_edm2_pkl}
    inc = None
    if a.from_adm_npz:
        z = np.load(a.from_adm_npz)
        ref["inception"] = {"mu": z["mu"], "sigma": z["sigma"], "source": a.from_adm_npz}
        inc = metrics.InceptionDetector(a.inception, device)
        print(f"pool features of the {len(z['arr_0'])} ADM reference images", flush=True)
        ds = data.ArrayDataset(z["arr_0"])
        ref["pool"] = features_of(ds, [inc], a.batch, 0, pool=True)["pool"]
    want = [m for m in a.metrics.split(",") if m and m not in ref]
    if a.data and want:
        dets = []
        if "inception" in want:
            inc = inc or metrics.InceptionDetector(a.inception, device)
            dets.append(inc)
        if "dinov2" in want:
            dets.append(metrics.DINOv2Detector(device))
        ds = data.open_source(a.data, a.resolution, a.max_images, a.seed)
        print(f"statistics {want} from {a.data}", flush=True)
        r = features_of(ds, dets, a.batch, a.workers)
        for k in want:
            ref[k] = r[k] | {"source": a.data}
    if a.data and a.pool_images and "pool" not in ref:
        inc = inc or metrics.InceptionDetector(a.inception, device)
        ds = data.open_source(a.data, a.resolution, a.pool_images, a.seed + 1)
        print(f"pool features of {a.pool_images} images of {a.data}", flush=True)
        ref["pool"] = features_of(ds, [inc], a.batch, a.workers, max_n=a.pool_images, pool=True)["pool"]
    if not ref:
        raise SystemExit("nothing to do")
    utils.torch_save_atomic(ref, a.out)
    print(f"-> {a.out}: " + ", ".join(f"{k}" + (f" ({len(v)})" if k == "pool" else "") for k, v in ref.items()))


if __name__ == "__main__":
    main()
