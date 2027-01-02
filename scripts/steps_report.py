#!/usr/bin/env python
"""Each solver alone, with full GC and with GC-R, on its default and on its selected time steps (CIFAR-10, EDM models).

  python scripts/steps_report.py results/cifar10_full.csv --prof profiles/full --nfes 4,5,6,8,10 --models uvp,cvp

The settings are those of the held-out selections in --prof, the FID is that of the run with the same model and method
tag in the results table (collect_results.py); "--" marks a run or a selection that is missing.  The second table gives
the held-out FID of DDIM for every kind of steps and every R.  Used by protocol/66_ddim_steps.sh."""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli  # noqa: E402

MODELS = {"uvp": "edm-cifar10-uncond-vp", "cvp": "edm-cifar10-cond-vp"}
SOLVERS = ["ddim", "dpmpp2m", "dpmpp3m", "unipc", "deis", "ipndm"]
STEPS = {0: "default", 1: "logSNR", 2: "flow time", 3: "quadratic", 4: "linear"}
COLUMNS = ["default: alone", "default: GC", "default: GC-R", "selected: alone", "selected: GC", "selected: GC-R"]


def options(solver, nfe, selection, gc):
    """(options, method) as sample.py builds them."""
    p = argparse.ArgumentParser()
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    a = p.parse_args(["--solver", solver, "--nfe", str(nfe)] + ["--gc"] * gc
                     + (["--select-from", selection] if selection else []))
    return a, cli.method_from_args(a)


def best_runs(path):
    """{(model, method tag): row}, with the most seed sets where a configuration has run under several names."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["model"], r["tag"])
            if r.get("fid") and (key not in out or int(r["seeds"]) > int(out[key]["seeds"])):
                out[key] = r
    return out


def cells(runs, prefix, model, solver, nfe):
    """The six settings of COLUMNS."""
    variant = f"{prefix}_unipc.json" if solver == "unipc" else ""
    steps = f"{prefix}_steps_{solver}"
    settings = [(variant, False), (variant, True), (f"{prefix}_gcrank_{solver}.json", True),
                (f"{steps}_alone.json", True), (f"{steps}_full.json", True), (f"{steps}.json", True)]
    out = []
    for k, (sel, gc) in enumerate(settings):
        try:
            a, m = options(solver, nfe, sel, gc)
        except (FileNotFoundError, ValueError):             # no such selection, or none for this NFE
            out.append("--")
            continue
        run = runs.get((model, m.tag()))
        text = "--" if run is None else f"{float(run['fid']):.2f}"
        note = ([STEPS[a.grid_choice]] if k >= 3 else []) + \
               ([f"R/d = {(m.gc_rank or 1.0) if m.gc else 0:g}"] if k in (2, 5) else [])
        out.append(text + (f" ({', '.join(note)})" if note else ""))
    return out


def held_out(path, nfes):
    """Rows of the held-out FID of a (grid_choice, gc_rank) selection: NFE, steps, FID per R; the best one is marked."""
    with open(path) as f:
        sel = json.load(f)
    ranks = []
    for key in next(iter(sel["fid"].values())):
        r = float(key.split(",")[1])
        if r not in ranks:
            ranks.append(r)
    ranks.sort(key=lambda r: {-1.0: 0.0, 0.0: 1.0}.get(r, r))                  # -1: no GC, 0: full GC (R = d)
    head = ["NFE", "steps"] + ["no GC" if r < 0 else f"R/d = {r or 1.0:g}" for r in ranks]
    rows = []
    for nfe in nfes:
        fid = {tuple(map(float, k.split(","))): v for k, v in sel["fid"].get(str(nfe), {}).items()}
        for g in sorted({k[0] for k in fid}):
            rows.append([str(nfe), STEPS[int(g)]] + [
                f"{fid[g, r]:.1f}" + ("*" if [g, r] == sel["best"][str(nfe)] else "") if (g, r) in fid else "--"
                for r in ranks])
    return head, rows


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="csv of collect_results.py")
    p.add_argument("--prof", default="profiles/full", help="directory of the held-out selections")
    p.add_argument("--nfes", default="4,5,6,8,10")
    p.add_argument("--models", default="uvp,cvp")
    a = p.parse_args()
    runs = best_runs(a.results)
    nfes = [int(n) for n in a.nfes.split(",")]
    for m in a.models.split(","):
        prefix = os.path.join(a.prof, f"cifar10_{m}")
        rows = [[s, str(n)] + cells(runs, prefix, MODELS[m], s, n) for s in SOLVERS for n in nfes]
        rows = [r for r in rows if any(not c.startswith("--") for c in r[2:])]
        print(f"## {MODELS[m]}: FID of the evaluation runs\n\n{table(['solver', 'NFE'] + COLUMNS, rows)}\n")
        f = f"{prefix}_steps_ddim.json"
        if os.path.exists(f):
            print(f"## {MODELS[m]}: DDIM, FID on the held-out seeds (* = selected)\n\n{table(*held_out(f, nfes))}\n")


if __name__ == "__main__":
    main()
