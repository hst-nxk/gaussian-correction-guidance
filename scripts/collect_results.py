#!/usr/bin/env python
"""Tables from the results of evaluate.py: mean +- std over seeds (runs with the same model and method tag).
Arguments are jsonl files of evaluate.py --results, or directories searched for <run>/metrics.json.

  python scripts/collect_results.py runs/cifar10 --metrics fid,fd_dinov2,precision,recall --csv results/cifar10.csv
  python scripts/collect_results.py results/cifar10.jsonl --filter dpmpp2m"""
import argparse
import collections
import csv
import glob
import json
import os
import re

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--metrics", default="fid,fd_dinov2,is,precision,recall")
    p.add_argument("--csv", default="")
    p.add_argument("--filter", default="", help="substring the method tag must contain")
    a = p.parse_args()
    rows = []
    for f in a.files:
        if os.path.isdir(f):
            for m in sorted(glob.glob(os.path.join(f, "**", "metrics.json"), recursive=True)):
                with open(m) as fh:
                    rows.append(json.load(fh))
            continue
        with open(f) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise SystemExit("no results found")
    keep = {}
    for r in rows:                                          # the last evaluation of a run wins
        keep[os.path.normpath(r["run"])] = r
    # a configuration is the directory above the seed-set directories <config>/s<k> (the protocol layout); runs
    # outside that layout are grouped by model and method tag
    groups = collections.defaultdict(list)
    for run, r in keep.items():
        if a.filter and a.filter not in r["tag"] and a.filter not in run:
            continue
        parent, leaf = os.path.split(run)
        key = parent if re.fullmatch(r"s\d+", leaf) else f"{r['model']}/{r['tag']}"
        groups[key].append(r)
    prefix = os.path.commonpath(list(groups)) if len(groups) > 1 else ""
    mets = [m for m in a.metrics.split(",") if m]
    table = []

    def order(item):
        name = os.path.relpath(item[0], prefix) if prefix else item[0]
        cfg, _, nfe = name.rpartition("_nfe")
        return (item[1][0]["model"], cfg if cfg else name, int(nfe) if nfe.isdigit() else 0)

    for key, rs in sorted(groups.items(), key=order):
        name = (os.path.relpath(key, prefix) if prefix else key).replace(os.sep, "/")
        cfg = name.rpartition("_nfe")[0] or name
        row = {"model": rs[0]["model"], "method": cfg, "nfe": rs[0]["nfe"], "seeds": len(rs),
               "n": rs[0]["n"], "forwards": rs[0].get("forwards_per_sample"), "tag": rs[0]["tag"]}
        for m in mets:
            v = [r[m] for r in rs if m in r]
            if v:
                row[m] = float(np.mean(v))
                row[m + "_std"] = float(np.std(v)) if len(v) > 1 else 0.0
        ms = [r["ms_per_sample"].get("sample") for r in rs if r.get("ms_per_sample")]
        if ms and all(x is not None for x in ms):
            row["ms_per_sample"] = float(np.mean(ms))
        ov = [r["solver_overhead_frac"] for r in rs if "solver_overhead_frac" in r]
        if ov:
            row["overhead"] = float(np.mean(ov))
        table.append(row)
    hdr = ["model", "method", "nfe", "seeds"] + mets + ["forwards", "ms_per_sample", "overhead"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for row in table:
        cells = []
        for h in hdr:
            v = row.get(h, "")
            if h in mets and v != "":
                cells.append(f"{v:.3f}" + (f" ± {row[h + '_std']:.3f}" if row.get(h + "_std") else ""))
            elif isinstance(v, float):
                cells.append(f"{v:.3g}")
            else:
                cells.append(str(v))
        print("| " + " | ".join(cells) + " |")
    if a.csv:
        keys = sorted({k for row in table for k in row})
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
