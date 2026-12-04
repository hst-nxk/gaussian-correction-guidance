#!/usr/bin/env python
"""Table of scripts/traj_error.py results: RMS integration error (mean +- standard error over samples) per method and
NFE, with the ratio GC / base when both are present.

  python scripts/collect_traj.py runs/full/traj --csv results/traj_full.csv > results/traj_full.md
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--csv", default="")
    p.add_argument("--spectrum", action="store_true", help="also print the per-eigen-bin variance ratios")
    a = p.parse_args()
    rows = defaultdict(dict)                  # (model dir, method) -> {nfe: (mean, se)}
    floors = {}
    for f in sorted(glob.glob(os.path.join(a.root, "**", "*.json"), recursive=True)):
        with open(f) as fh:
            r = json.load(fh)
        group = os.path.relpath(os.path.dirname(f), a.root)
        name = re.sub(r"_nfe\d+$", "", os.path.splitext(os.path.basename(f))[0])
        rows[(group, name)][r["nfe"]] = (r["rms"]["mean"], r["rms"]["se"])
        floors[group] = r["ref_floor"]["mean"]
    out = []
    for group in sorted({g for g, _ in rows}):
        names = sorted(n for g, n in rows if g == group)
        nfes = sorted({k for n in names for k in rows[(group, n)]})
        print(f"\n### {group} (reference floor {floors[group]:.1e})\n")
        print("| method | " + " | ".join(f"NFE {k}" for k in nfes) + " |")
        print("|---|" + "---|" * len(nfes))
        for n in names:
            cells = []
            for k in nfes:
                v = rows[(group, n)].get(k)
                cell = "" if v is None else f"{v[0]:.4f} ± {v[1]:.4f}"
                base = rows.get((group, n.replace("+gc", "")), {}).get(k) if "+gc" in n else None
                if v is not None and base is not None and base[0] > 0:
                    cell += f" (×{v[0] / base[0]:.2f})"
                cells.append(cell)
                if v is not None:
                    out.append({"group": group, "method": n, "nfe": k, "rms": v[0], "se": v[1],
                                "floor": floors[group]})
            print(f"| {n} | " + " | ".join(cells) + " |")
    if a.spectrum:
        # Var(sampler) / Var(reference) per eigen-bin (largest eigenvalues first), and RMS tail quantiles
        for f in sorted(glob.glob(os.path.join(a.root, "**", "*.json"), recursive=True)):
            with open(f) as fh:
                r = json.load(fh)
            if "spectrum" not in r:
                continue
            name = os.path.relpath(f, a.root).replace(os.sep, "/").replace(".json", "")
            vr = " ".join(f"{b['var_ratio']:.2f}" for b in r["spectrum"])
            mse = " ".join(f"{b['mse']:.1e}" for b in r["spectrum"])
            q = r.get("rms_q", {})
            print(f"{name:42s} var {vr} | mse {mse} | p90 {q.get('0.9', 0):.3f} p99 {q.get('0.99', 0):.3f}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["group", "method", "nfe", "rms", "se", "floor"])
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
