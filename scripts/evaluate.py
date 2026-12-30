#!/usr/bin/env python
"""Merge the rank files of sample.py runs and compute FID, FD_DINOv2, Inception score, precision and recall.

  python scripts/evaluate.py --ref refs/cifar10.pt --runs runs/cifar10/uvp/*/s* --results results/cifar10.jsonl

Writes <run>/metrics.json and appends one line per run to --results (model, method tag, NFE, seeds, metrics,
forward passes and wall-clock per sample).  --export-npz writes the merged uint8 samples of a --save-npz run as one
ADM-evaluator npz (arr_0, sorted by seed)."""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import metrics, utils  # noqa: E402


def load_run(run):
    files = sorted(glob.glob(os.path.join(run, "rank*_of*.pt")))
    if not files:
        raise FileNotFoundError(f"no rank files in {run}")
    worlds = {int(os.path.basename(f).split("_of")[1][:-3]) for f in files}
    if len(worlds) != 1:
        raise RuntimeError(f"{run}: rank files from runs with different world sizes {worlds}")
    world = worlds.pop()
    if len(files) != world:
        raise RuntimeError(f"{run}: {len(files)} of {world} rank files present")
    return [torch.load(f, map_location="cpu", weights_only=False) for f in files]


def evaluate_run(run, ref, pr=True, k=3, device="cuda"):
    parts = load_run(run)
    cfg = json.load(open(os.path.join(run, "config.json")))
    seeds = torch.cat([p["seeds"] for p in parts])
    expected = cfg.get("n_seeds")
    if len(torch.unique(seeds)) != len(seeds) or (expected and len(seeds) != expected):
        raise RuntimeError(f"{run}: {len(seeds)} samples, {len(torch.unique(seeds))} unique, {expected} expected")
    order = torch.argsort(seeds)
    out = {"run": run, "model": parts[0]["model"], "tag": parts[0]["tag"], "nfe": parts[0]["nfe"], "n": len(seeds),
           "seed_min": int(seeds.min()), "seed_max": int(seeds.max()),
           "forwards_per_sample": float(np.mean([p["forwards_per_sample"] for p in parts]))}
    for name, key in (("inception", "fid"), ("inception-pt", "fid"), ("dinov2", "fd_dinov2")):
        if name in parts[0]["stats"] and name in ref:
            n, s1, s2 = metrics.merge_states([p["stats"][name] for p in parts])
            mu, sigma = metrics.mu_sigma(n, s1, s2)
            out[key] = metrics.frechet_distance(mu, sigma, np.asarray(ref[name]["mu"], np.float64),
                                                np.asarray(ref[name]["sigma"], np.float64))
    if "probs" in parts[0]:
        probs = torch.cat([p["probs"] for p in parts])[order].float().numpy()
        out["is"], out["is_std"] = metrics.inception_score(probs)
    if pr and "pool" in parts[0] and ref.get("pool") is not None:
        fake = torch.cat([p["pool"] for p in parts])[order].float()
        out["precision"], out["recall"] = metrics.precision_recall(fake, ref["pool"].float(), k=k, device=device)
    tim = {}
    for p in parts:
        for key, v in p["timing"].items():
            tim[key] = tim.get(key, 0.0) + v
    n = len(seeds)
    out["ms_per_sample"] = {k_: 1000 * v / n for k_, v in tim.items()}       # summed over ranks = GPU-time
    if "network" in tim and "sample" in tim:
        out["solver_overhead_frac"] = (tim["sample"] - tim["network"]) / tim["sample"]
    out["timing_synced"] = bool(parts[0].get("timing_synced"))
    out["device"] = parts[0].get("device")
    out["method"] = cfg.get("method")
    out["gauss"] = cfg.get("gauss")
    return out


def export_npz(run, dest):
    files = sorted(glob.glob(os.path.join(run, "samples_rank*_of*.npz")))
    zs = [np.load(f) for f in files]
    x = np.concatenate([z["arr_0"] for z in zs])
    s = np.concatenate([z["seeds"] for z in zs])
    o = np.argsort(s)
    np.savez(dest, arr_0=x[o])
    print(f"{len(x)} images -> {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--ref", required=True, help="reference file of make_ref_stats.py")
    p.add_argument("--results", default="", help="jsonl file to append to")
    p.add_argument("--no-pr", action="store_true")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--export-npz", default="")
    p.add_argument("--force", action="store_true", help="recompute runs that already have metrics.json")
    a = p.parse_args()
    ref = torch.load(a.ref, map_location="cpu", weights_only=False)
    for run in a.runs:
        if not os.path.isdir(run):
            continue
        mfile = os.path.join(run, "metrics.json")
        if os.path.isfile(mfile) and not a.force:
            print(f"{run}: metrics.json exists (use --force)")
            continue
        try:
            out = evaluate_run(run, ref, pr=not a.no_pr, k=a.k)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"skip {run}: {e}")
            continue
        if os.path.isfile(mfile):      # --force on a run stripped by strip_pool.py: keep its precision / recall / IS
            old = json.load(open(mfile))
            for key in ("precision", "recall", "is", "is_std"):
                if key not in out and key in old:
                    out[key] = old[key]
        utils.save_json(out, mfile)
        if a.results:
            utils.append_jsonl(out, a.results)
        msg = " ".join(f"{k}={out[k]:.4g}" for k in ("fid", "fd_dinov2", "is", "precision", "recall") if k in out)
        print(f"{out['model']} {out['tag']} n={out['n']}: {msg}")
        if a.export_npz:
            export_npz(run, a.export_npz)


if __name__ == "__main__":
    main()
