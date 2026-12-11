#!/usr/bin/env python
"""Move aside the runs whose held-out selection changed after they were sampled (e.g. GC-R runs once the no-GC
candidate joined the rank selection, protocol/lib.sh gc_rank_jobs).  A run is stale when its config.json has
--select-from FILE and the method it recorded differs from what FILE now selects for its NFE.  Stale seed-set
directories move to STALE_ROOT/<same path> (outside the run tree, so collect_results.py no longer sees them); the
protocols then sample them again (sample.py --skip-existing).

  python scripts/stale_rsel.py runs/full --stale-root runs_stale/full [--dry]"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli  # noqa: E402


def expected(args):
    """Method fields that the selection file now sets for the run's NFE."""
    a = argparse.Namespace(**args)
    a.select_from = args["select_from"]
    m = cli.method_from_args(a)
    return {"gc": m.gc, "gc_rank": m.gc_rank, "variant": m.variant, "teleport": m.teleport,
            "cas_first_var": m.cas_first_var, "final_mean": m.final_mean, "grid": m.grid}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+")
    p.add_argument("--stale-root", required=True)
    p.add_argument("--match", default="_gcrank_", help="only runs whose --select-from path contains this")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    moved = 0
    for root in a.roots:
        for cfg_file in sorted(glob.glob(os.path.join(root, "**", "config.json"), recursive=True)):
            with open(cfg_file) as f:
                cfg = json.load(f)
            args = cfg.get("args", {})
            sel = args.get("select_from") or ""
            if a.match not in sel or not os.path.exists(sel):
                continue
            want = expected(args)
            have = cfg["method"]
            diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
            if not diff:
                continue
            run = os.path.dirname(cfg_file)
            dest = os.path.join(a.stale_root, os.path.relpath(run, os.path.commonpath([root, run])))
            if os.path.exists(dest):
                dest += time.strftime("_%Y%m%d-%H%M%S")
            print(f"stale {run}: {diff} -> {dest}")
            moved += 1
            if not a.dry:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.move(run, dest)
    print(f"{moved} stale run(s){' (dry run)' if a.dry else ''}")


if __name__ == "__main__":
    main()
