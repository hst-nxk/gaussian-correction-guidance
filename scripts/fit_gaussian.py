#!/usr/bin/env python
"""Fit the Gaussian models of the data: mean, total covariance, class means and pooled within-class covariance, their
eigendecompositions, diagonals, and the stationary (DCT x colour) blocks.  Everything is accumulated in float64.

  CIFAR-10      python scripts/fit_gaussian.py --data cifar10:data --flip --out stats/cifar10.pt
  ImageNet-64   python scripts/fit_gaussian.py --data folder:$IMAGENET/train --resolution 64 --flip --out stats/img64.pt
  ImageNet-256  python scripts/fit_gaussian.py --data folder:$IMAGENET/train --resolution 256 --flip \\
                    --encode-vae mse --out stats/in256_latents.pt          (SiT latents, scale 0.18215)
  fewer images  ... --max-images 5000 --seed 1 --out stats/cifar10_n5000_s1.pt   (ablation)

Output (torch.save): shape, n, mean, total {lam, U}, within {lam, U} (or None), class_means, class_counts, diag_total,
diag_within, dct_total {e, V}, dct_within, source.  Eigenvectors are stored in float32, eigenvalues in float64.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import data, utils  # noqa: E402
from gcgg.gaussian import dct_matrix  # noqa: E402


def eig(C, device):
    lam, U = torch.linalg.eigh(C.to(device, torch.float64))
    order = torch.argsort(lam, descending=True)
    return {"lam": lam[order].cpu(), "U": U[:, order].to(torch.float32).cpu()}


def dct_blocks(M2, n_eff, mY_outer):
    """Per-frequency colour covariance (H, W, C, C) -> eigenvalues e (H, W, C) and eigenvectors V (H, W, C, C)."""
    cov = (M2 - mY_outer) / n_eff
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    e, V = torch.linalg.eigh(cov)
    return {"e": e.clamp_min(0).cpu(), "V": V.to(torch.float32).cpu()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="source spec of gcgg/data.py")
    p.add_argument("--out", required=True)
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--flip", action="store_true", help="add the horizontal flip of every image")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-classes", type=int, default=None, help="default: max label + 1 (0 = ignore labels)")
    p.add_argument("--encode-vae", default="", choices=["", "mse", "ema"], help="fit SD-VAE latents (SiT)")
    p.add_argument("--vae-path", default=None)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-dct", action="store_true")
    a = p.parse_args()
    utils.setup_torch()
    dev = utils.pick_device(0)
    ds = data.open_source(a.data, a.resolution, a.max_images, a.seed)
    vae = None
    if a.encode_vae:
        from gcgg.models.sit import VAEOnly
        vae = VAEOnly(dev, a.encode_vae, a.vae_path)
    gen = torch.Generator(dev).manual_seed(a.seed)

    n, s1, s2, csum, ccnt, M2, shape = 0, None, None, None, None, None, None
    DH = DW = None
    K = a.num_classes
    t0 = time.time()
    for bi, (u8, lab) in enumerate(data.loader(ds, a.batch, a.workers)):
        if a.flip:
            u8 = torch.cat([u8, u8.flip(-1)])
            lab = torch.cat([lab, lab])
        if vae is not None:
            x = vae.encode(u8, generator=gen).to(torch.float64)
            shp = (4, u8.shape[-2] // 8, u8.shape[-1] // 8)
        else:
            x = (u8.to(dev, torch.float64) / 127.5 - 1).reshape(u8.shape[0], -1)
            shp = tuple(u8.shape[1:])
        if s1 is None:
            shape = shp
            d = x.shape[1]
            s1 = torch.zeros(d, dtype=torch.float64, device=dev)
            s2 = torch.zeros(d, d, dtype=torch.float64, device=dev)
            C, H, W = shape
            DH, DW = dct_matrix(H).to(dev), dct_matrix(W).to(dev)
            M2 = torch.zeros(H, W, C, C, dtype=torch.float64, device=dev)
            K = K if K is not None else 1000
            csum = torch.zeros(K, d, dtype=torch.float64, device=dev)
            ccnt = torch.zeros(K, dtype=torch.float64, device=dev)
        n += x.shape[0]
        s1 += x.sum(0)
        s2 += x.T @ x
        lab = lab.to(dev)
        if K and (lab >= 0).all():
            if int(lab.max()) >= K:
                raise ValueError(f"label {int(lab.max())} >= --num-classes {K}")
            csum.index_add_(0, lab, x)
            ccnt.index_add_(0, lab, torch.ones_like(lab, dtype=torch.float64))
        if not a.no_dct:
            Y = DH @ x.reshape(-1, *shape) @ DW.T
            M2 += torch.einsum("bchw,bdhw->hwcd", Y, Y)
        if bi % 50 == 0:
            print(f"  {n} vectors, {time.time() - t0:.0f} s", flush=True)
    print(f"{n} vectors of dimension {s1.numel()} in {time.time() - t0:.0f} s; eigendecompositions ...", flush=True)

    mean = s1 / n
    cov = (s2 - n * torch.outer(mean, mean)) / (n - 1)
    st = {"shape": shape, "n": n, "mean": mean.cpu(), "total": eig(cov, dev), "diag_total": torch.diagonal(cov).cpu(),
          "within": None, "class_means": None, "class_counts": None, "source": a.data, "flip": a.flip,
          "max_images": a.max_images, "seed": a.seed, "latent_vae": a.encode_vae or None}
    present = ccnt > 0
    labelled = float(ccnt.sum()) == n and int(present.sum()) > 1
    if labelled:
        Kp = int(present.sum())
        cm = csum[present] / ccnt[present, None]
        between = (csum[present] / ccnt[present, None].sqrt())
        within = (s2 - between.T @ between) / (n - Kp)
        st["within"] = eig(within, dev)
        st["diag_within"] = torch.diagonal(within).cpu()
        full_cm = torch.zeros_like(csum)
        full_cm[present] = cm
        st["class_means"] = full_cm.to(torch.float32).cpu()
        st["class_counts"] = ccnt.cpu()
        del within
    del cov
    if not a.no_dct:
        C, H, W = shape
        mY = DH @ mean.reshape(shape) @ DW.T                                       # (C, H, W)
        st["dct_total"] = dct_blocks(M2, n - 1, n * torch.einsum("chw,dhw->hwcd", mY, mY))
        if labelled:
            Yc = DH @ (csum[present] / ccnt[present, None]).reshape(-1, *shape) @ DW.T   # class means, DCT domain
            outer = torch.einsum("k,kchw,kdhw->hwcd", ccnt[present], Yc, Yc)
            st["dct_within"] = dct_blocks(M2, n - int(present.sum()), outer)
    lam = st["total"]["lam"]
    print(f"total covariance: tr {float(lam.sum()):.2f}, lam_max {float(lam[0]):.3g}, lam_min {float(lam[-1]):.3g}"
          + (f"; within-class tr {float(st['within']['lam'].sum()):.2f} over {int(present.sum())} classes" if labelled else ""))
    utils.torch_save_atomic(st, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
