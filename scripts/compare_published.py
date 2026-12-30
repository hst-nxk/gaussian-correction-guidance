#!/usr/bin/env python
"""Our FIDs of protocol/05_reproduce_cifar10.sh next to the numbers the authors published for the same model
(EDM CIFAR-10 uncond-VP, 50k samples).

  python scripts/compare_published.py results/reproduce_cifar10_full.csv            (EDM uncond-VP, protocol/05)
  python scripts/compare_published.py results/reproduce_icfm_full.csv --table arex  (TorchCFM I-CFM, protocol/06)
  python scripts/compare_published.py results/cifar10_full.csv --table settings     (EDM VP models, protocol/64)
  python scripts/compare_published.py results/sana_full.csv profiles/full/sana_rho_ab2.json --table sana
                                                                                     (SANA on MJHQ-30K, protocol/65)"""
import argparse
import csv
import json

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
# 80 -> 0.002, no denoising step; DEIS-tAB3 (four nodes) on quadratic VP time steps; iPNDM order 4.  Their DPM-Solver++ and UniPC
# clip the data prediction to [-1, 1] (dynamic thresholding), so those two are compared with DPM-Solver-v3 only.
DIFFSAMPLER = {
    "ddim": {5: 49.66, 6: 35.62, 8: 22.32, 10: 15.69},
    "ipndm": {5: 13.59, 6: 7.05, 8: 3.69, 10: 2.77},
    "deis-tab3": {5: 14.39, 6: 9.40, 8: 5.55, 10: 4.09},
    "heun": {6: 99.74, 8: 38.06, 10: 15.93},
}

# Lin et al. (2026, AREX), Table 1: TorchCFM I-CFM, uniform t on [1e-3, 1], 50k samples, pytorch-fid against the
# training set.  Their DPM-Solver++ / UniPC: diffusers schedulers with the order selected on held-out seeds.
AREX = {
    "arex-ab2": {4: 12.20, 8: 5.39, 16: 3.50},
    "arex-ab3": {4: 12.35, 8: 5.58, 16: 3.60},
    "arex-ab2-nophi": {4: 23.67},          # Table 14 (AREX-AB2 without the profile)
    "cab": {4: 23.77, 8: 8.91, 16: 5.85},
    "ddim": {4: 51.88, 8: 17.46, 16: 9.15},
    "dpmpp": {4: 43.18, 8: 11.48, 16: 6.74},
    "unipc": {4: 36.53, 8: 10.49, 16: 7.14},
}
# Wang & Vastola (TMLR 2024), Fig. 31, EDM uncond-VP: analytical teleportation with the samplers of the DPM-Solver-v3
# code (order 3, uniform logSNR steps from the skip level to 0.002), 50k samples.  The skip level is the best of
# {1, 2.5, 5, 10, 20, 40, 80} on the reported FID, ours is selected on held-out seeds.  UniPC = the better of bh1 and
# bh2 at each NFE.  The rows without teleportation are their skip level 80.
TELEPORT = {
    "uvp/dpmpp3m": {5: 25.15, 6: 12.25, 8: 4.56, 10: 3.07},
    "uvp/unipc": {5: 24.03, 6: 11.46, 8: 4.00, 10: 2.97},
    "uvp/dpmv3": {5: 12.42, 6: 8.73, 8: 3.62, 10: 2.65},
    "uvp/tele+unipc": {5: 7.53, 6: 5.49, 8: 3.50, 10: 2.59},
    "uvp/tele+dpmv3": {5: 9.63, 6: 5.51, 8: 2.86, 10: 2.45},
}
# CAB (arXiv 2605.16736), Tables 8 and 14 (order 3 with the second-order corrector), "CIFAR-10 (VP)", 50k samples.  The
# text calls the model unconditional, but the FID of 1.77 at 40 NFE is below the 1.97 of EDM's unconditional VP model
# and close to the 1.79 of the class-conditional one.
CAB = {
    "cvp/cab": {6: 7.81, 8: 4.32, 10: 3.11},
    "cvp/cab3": {4: 22.80, 6: 7.62, 8: 4.15, 10: 3.00},
    "uvp/cab": {6: 7.81, 8: 4.32, 10: 3.11},
}
# Lin et al. (2026, AREX), Table 3: SANA-0.6B at 512 x 512, CFG 4.5, FID of the SANA toolkit on the last 29,000 prompts
# of MJHQ-30K; DPM-Solver++(2M) and UniPC are the factory schedulers of the pipeline (order 2), AREX is AREX-C at
# rho = 0.35.
SANA = {
    "dpmpp2m": {4: 23.77, 5: 15.27, 6: 11.85, 7: 10.09, 8: 9.07, 9: 8.44, 10: 8.18},
    "unipc": {4: 25.54, 5: 15.72, 6: 12.29, 7: 10.53, 8: 9.57, 9: 8.88, 10: 8.57},
    "arex-ab2": {4: 8.29, 5: 7.02, 6: 6.69, 7: 6.55, 8: 6.49, 9: 6.54, 10: 6.51},
    "arex-ab3": {4: 10.08, 5: 7.67, 6: 7.02, 7: 6.84, 8: 6.68, 9: 6.68, 10: 6.61},
}
# Table 9 of the same paper: FID on the first 1,000 prompts, on which rho was selected (json files of select_rho.py)
SANA_HELD_OUT = {
    "arex-ab2 rho=0.2": {4: 58.52, 8: 48.76},
    "arex-ab2 rho=0.35": {4: 53.62, 8: 48.24},
    "arex-ab2 rho=0.5": {4: 55.76, 8: 48.25},
    "arex-ab3 rho=0.2": {4: 88.13, 8: 49.29},
    "arex-ab3 rho=0.35": {4: 55.59, 8: 48.29},
    "arex-ab3 rho=0.5": {4: 55.93, 8: 48.30},
}
# a published row that is the best of several of our runs (the variant or order the authors selected)
BEST_OF = {
    "edm": {"unipc": ("unipc-bh1", "unipc-bh2")},
    "arex": {"dpmpp": ("dpmpp2m", "dpmpp3m"), "unipc": ("unipc-bh2-o2", "unipc-bh2-o3")},
}
TABLES = {
    "edm": (("DPM-Solver-v3 Tab. 1", DPMV3), ("diff-sampler README", DIFFSAMPLER)),
    "arex": (("AREX Tab. 1", AREX),),
    "settings": (("Wang & Vastola Fig. 31", TELEPORT), ("CAB Tab. 8 / 14", CAB),
                 ("diff-sampler README", {"uvp/deis-tab3": {4: 25.66, **DIFFSAMPLER["deis-tab3"]}})),
    "sana": (("AREX Tab. 9", SANA_HELD_OUT), ("AREX Tab. 3", SANA)),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="csv of collect_results.py; json of select_rho.py for AREX's rho (sana)")
    p.add_argument("--table", default="edm", choices=sorted(TABLES))
    p.add_argument("--tolerance", type=float, default=0.0,
                   help="exit status 1 if one of our values differs from the published one by more than this percentage")
    p.add_argument("--tolerance-for", default="", help="substring of the methods that --tolerance looks at")
    a = p.parse_args()
    ours, off = {}, []
    for f in a.files:
        if f.endswith(".json"):
            with open(f) as fh:
                sel = json.load(fh)
            for n, fids in sel["fid"].items():
                for rho, v in fids.items():
                    ours[(f"arex-{sel['scheme']} rho={float(rho):g}", int(n))] = v
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh):
                ours[(r["method"], int(float(r["nfe"])))] = float(r["fid"])
    print(f"| method | NFE | ours{'' if a.table == 'sana' else ' (50k)'} | published | source | difference |")
    print("|---|---|---|---|---|---|")
    for src, table in TABLES[a.table]:
        for m, vals in table.items():
            for n, pub in vals.items():
                names = BEST_OF.get(a.table, {}).get(m)
                if names:
                    cand = [ours[(k, n)] for k in names if (k, n) in ours]
                    v = min(cand) if cand else None
                else:
                    v = ours.get((m, n))
                cell = f"{v:.2f}" if v is not None else "-"
                diff = f"{v - pub:+.2f}" if v is not None else "-"
                print(f"| {m} | {n} | {cell} | {pub:.2f} | {src} | {diff} |")
                if a.tolerance and a.tolerance_for in m and v is not None and abs(v - pub) > a.tolerance / 100 * pub:
                    off.append(f"{m} at {n} NFE")
    if off:
        raise SystemExit(f"more than {a.tolerance:g} percent from the published value: " + ", ".join(off))


if __name__ == "__main__":
    main()
