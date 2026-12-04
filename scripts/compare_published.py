#!/usr/bin/env python
"""Our FIDs of protocol/05_reproduce_cifar10.sh next to the numbers the authors published for the same model
(EDM CIFAR-10 uncond-VP, 50k samples).

  python scripts/compare_published.py results/reproduce_cifar10_full.csv            (EDM uncond-VP, protocol/05)
  python scripts/compare_published.py results/reproduce_icfm_full.csv --table arex  (TorchCFM I-CFM, protocol/06)"""
import argparse
import csv

# DPM-Solver-v3 (Zheng et al., NeurIPS 2023), Table 1, EDM block; logSNR grid 80 -> 0.002 (Heun: EDM grid),
# multistep order 3, UniPC = the better of bh1 and bh2 at each NFE.
DPMV3 = {
    "dpmpp3m": {5: 24.54, 6: 11.85, 8: 4.36, 10: 2.91},
    "unipc": {5: 23.52, 6: 11.10, 8: 3.86, 10: 2.85},
    "heun": {5: 320.80, 6: 103.86, 8: 39.66, 10: 16.57},
    "dpmv3": {5: 12.21, 6: 8.56, 8: 3.50, 10: 2.51},
}
# diff-sampler (Zhou et al., the code of AMED-Solver, CVPR 2024; github.com/zju-pi/diff-sampler @ 12513d1,
# diff-solvers-main/README.md, "FID on CIFAR-10"; the even-NFE values are also AMED Table 10): rho = 7 grid
# 80 -> 0.002, no denoising step; DEIS-tAB3 on quadratic VP time steps; iPNDM order 4.  Their DPM-Solver++ and UniPC
# clip the data prediction to [-1, 1] (dynamic thresholding), so those two are compared with DPM-Solver-v3 only.
DIFFSAMPLER = {
    "ddim": {5: 49.66, 6: 35.62, 8: 22.32, 10: 15.69},
    "ipndm": {5: 13.59, 6: 7.05, 8: 3.69, 10: 2.77},
    "deis": {5: 14.39, 6: 9.40, 8: 5.55, 10: 4.09},
    "heun": {6: 99.74, 8: 38.06, 10: 15.93},
}

# Lin et al. (2026, AREX), Table 1: TorchCFM I-CFM, uniform t on [1e-3, 1], 50k samples, pytorch-fid against the
# training set.  Their DPM-Solver++ / UniPC: diffusers schedulers with the order selected on held-out seeds.
AREX = {
    "arex-ab2": {4: 12.20, 8: 5.39, 16: 3.50},
    "arex-ab3": {4: 12.35, 8: 5.58, 16: 3.60},
    "arex-ab2-nophi": {4: 23.67},          # revised paper, Table 14 (AREX-AB2 without the profile; ICLR rebuttal)
    "cab": {4: 23.77, 8: 8.91, 16: 5.85},
    "ddim": {4: 51.88, 8: 17.46, 16: 9.15},
    "dpmpp": {4: 43.18, 8: 11.48, 16: 6.74},
    "unipc": {4: 36.53, 8: 10.49, 16: 7.14},
}
# a published row that is the best of several of our runs (the variant or order the authors selected)
BEST_OF = {
    "edm": {"unipc": ("unipc-bh1", "unipc-bh2")},
    "arex": {"dpmpp": ("dpmpp2m", "dpmpp3m"), "unipc": ("unipc-bh2-o2", "unipc-bh2-o3")},
}
TABLES = {
    "edm": (("DPM-Solver-v3 Tab. 1", DPMV3), ("diff-sampler README", DIFFSAMPLER)),
    "arex": (("AREX Tab. 1", AREX),),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--table", default="edm", choices=sorted(TABLES))
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    ours = {}
    for r in rows:
        ours[(r["method"], int(float(r["nfe"])))] = float(r["fid"])
    print("| method | NFE | ours (50k) | published | source | difference |")
    print("|---|---|---|---|---|---|")
    for src, table in TABLES[a.table]:
        for m, vals in table.items():
            for n, pub in vals.items():
                names = BEST_OF[a.table].get(m)
                if names:
                    cand = [ours[(k, n)] for k in names if (k, n) in ours]
                    v = min(cand) if cand else None
                else:
                    v = ours.get((m, n))
                cell = f"{v:.2f}" if v is not None else "-"
                diff = f"{v - pub:+.2f}" if v is not None else "-"
                print(f"| {m} | {n} | {cell} | {pub:.2f} | {src} | {diff} |")


if __name__ == "__main__":
    main()
