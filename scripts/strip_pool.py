#!/usr/bin/env python
"""Free disk space: drop the Inception pool features and probabilities from the rank files of evaluated runs.

A 50k-sample rank file keeps float64 feature statistics (about 42 MB, needed for FID and FD_DINOv2), float16 pool
features (205 MB, used once for precision / recall) and float16 Inception probabilities (100 MB, used once for the
Inception score).  Once evaluate.py has written metrics.json with these metrics, the pool and probabilities are no
longer needed.  This script removes them from runs whose metrics.json already holds precision, recall and IS, and
keeps everything else (statistics, seeds, timing).  evaluate.py keeps the stored precision / recall / IS of such runs
even with --force.

  python scripts/strip_pool.py runs/full runs/quick --dry-run     # report only
  python scripts/strip_pool.py runs/full runs/quick               # strip

Safe while a protocol is running: a run is touched only after its metrics.json exists, which evaluate.py writes after
sample.py has written the rank files."""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import utils  # noqa: E402

DROP = ("pool", "probs")
NEEDS = {"pool": ("precision", "recall"), "probs": ("is",)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+", help="directories searched recursively for evaluated runs")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    n_files, freed, skipped = 0, 0, 0
    for root in a.roots:
        for mfile in sorted(glob.glob(os.path.join(root, "**", "metrics.json"), recursive=True)):
            run = os.path.dirname(mfile)
            try:
                m = json.load(open(mfile))
            except (OSError, json.JSONDecodeError):
                print(f"skip {run}: unreadable metrics.json")
                skipped += 1
                continue
            for f in sorted(glob.glob(os.path.join(run, "rank*_of*.pt"))):
                before = os.path.getsize(f)
                st = torch.load(f, map_location="cpu", weights_only=False)
                drop = [k for k in DROP if st.get(k) is not None]
                if not drop:
                    continue
                missing = [k for k in drop for key in NEEDS[k] if key not in m]
                if missing:
                    print(f"skip {f}: metrics.json lacks the metrics of {sorted(set(missing))}")
                    skipped += 1
                    continue
                if a.dry_run:
                    approx = sum(st[k].numel() * st[k].element_size() for k in drop)
                    freed += approx
                    n_files += 1
                    continue
                for k in drop:
                    st.pop(k)
                st["stripped"] = sorted(set(st.get("stripped", [])) | set(drop))
                utils.torch_save_atomic(st, f)
                freed += before - os.path.getsize(f)
                n_files += 1
    verb = "would free" if a.dry_run else "freed"
    print(f"{n_files} rank files, {verb} {freed / 2**30:.1f} GiB; {skipped} skipped")


if __name__ == "__main__":
    main()
