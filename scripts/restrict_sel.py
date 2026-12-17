"""Restrict a finished joint selection to fixed values of some of its parameters, without new evaluations.

    python scripts/restrict_sel.py IN.json OUT.json --fix variant=1
reads a selection of select_rho.py (e.g. param variant,gc_rank), keeps the candidates with variant = 1 and selects the
best of them for every NFE.  OUT keeps the full parameter list, so sample.py --select-from OUT sets every parameter.
Used by protocol/46_review.sh to compare UniPC with a fixed variant, with and without GC-R."""
import argparse
import json
import os


def restrict(sel, fix):
    params = sel["param"].split(",")
    idx = {params.index(k): float(v) for k, v in fix.items()}
    res = dict(sel, fid={}, best={}, values=f"{sel.get('values', '')} restricted to {fix}")
    for nfe, d in sel["fid"].items():
        keep = {k: f for k, f in d.items()
                if all(abs(float(k.split(",")[i]) - v) < 1e-9 for i, v in idx.items())}
        if not keep:
            raise SystemExit(f"NFE {nfe}: no candidate with {fix}")
        res["fid"][nfe] = keep
        best = min(keep.items(), key=lambda kv: kv[1])[0]
        res["best"][nfe] = [float(v) for v in best.split(",")]
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--fix", nargs="+", required=True, help="name=value")
    a = p.parse_args()
    with open(a.inp) as f:
        sel = json.load(f)
    res = restrict(sel, dict(x.split("=", 1) for x in a.fix))
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, a.out)
    print(f"{a.out}: {res['best']}")


if __name__ == "__main__":
    main()
