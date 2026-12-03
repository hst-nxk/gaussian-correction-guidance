#!/usr/bin/env python
"""Our FIDs of protocol/05_reproduce_cifar10.sh next to the numbers the authors published for the same model
(EDM CIFAR-10 uncond-VP, 50k samples).

  python scripts/compare_published.py results/reproduce_cifar10_full.csv"""
import csv
import sys

# DPM-Solver-v3 (Zheng et al., NeurIPS 2023), Table 1, EDM block; logSNR grid 80 -> 0.002 (Heun: EDM grid),
# multistep order 3, UniPC = the better of bh1 and bh2 at each NFE.
DPMV3 = {
    "dpmpp3m": {5: 24.54, 6: 11.85, 8: 4.36, 10: 2.91},
    "unipc": {5: 23.52, 6: 11.10, 8: 3.86, 10: 2.85},
    "heun": {5: 320.80, 6: 103.86, 8: 39.66, 10: 16.57},
    "dpmv3": {5: 12.21, 6: 8.56, 8: 3.50, 10: 2.51},
}
# Zhou et al. (CVPR 2024, AMED-Solver), Table 10, even NFE (without the analytical first step), rho = 7 grid.
AMED = {
    "ddim": {6: 35.62, 8: 22.32, 10: 15.69},
    "ipndm": {6: 7.05, 8: 3.69, 10: 2.77},
}


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    ours = {}
    for r in rows:
        ours[(r["method"], int(float(r["nfe"])))] = float(r["fid"])
    print("| method | NFE | ours (50k) | published | source | difference |")
    print("|---|---|---|---|---|---|")
    for src, table in (("DPM-Solver-v3 Tab. 1", DPMV3), ("AMED Tab. 10", AMED)):
        for m, vals in table.items():
            for n, pub in vals.items():
                if m == "unipc":
                    cand = [ours[k] for k in ((f"unipc-bh1", n), (f"unipc-bh2", n)) if k in ours]
                    v = min(cand) if cand else None
                else:
                    v = ours.get((m, n))
                cell = f"{v:.2f}" if v is not None else "-"
                diff = f"{v - pub:+.2f}" if v is not None else "-"
                print(f"| {m} | {n} | {cell} | {pub:.2f} | {src} | {diff} |")


if __name__ == "__main__":
    main()
