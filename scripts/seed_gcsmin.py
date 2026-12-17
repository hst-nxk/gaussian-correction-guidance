"""Joint held-out selection of the GC rank and the time restriction gc_s_min (protocol/45_followup.sh).

seed:  python scripts/seed_gcsmin.py IN_gcrank.json OUT_gcsmin.json --smins 0.1,1,5
    Starts OUT from the finished rank selection IN (param gc_rank or variant,gc_rank): every candidate of IN becomes
    the candidate (..., gc_s_min = 0), which is the same sampler, and the no-GC candidates (gc_rank = -1) are copied to
    every gc_s_min, which never acts without GC.  select_rho.py --extend then evaluates only the candidates with
    GC and gc_s_min > 0 on the same held-out seeds.  OUT is left alone if it exists.
check: python scripts/seed_gcsmin.py OUT_gcsmin.json --needs-run NFE
    Exit status 0 if the selection for NFE uses GC with gc_s_min > 0 (a new sampler, worth a 50k run), 1 otherwise
    (the same as GC-R, whose run exists)."""
import argparse
import json
import os
import sys


def key(vals):
    return ",".join(f"{v:g}" for v in vals)


def seed(src, out, smins):
    with open(src) as f:
        old = json.load(f)
    params = old["param"].split(",")
    if params[-1] != "gc_rank":
        raise SystemExit(f"{src}: param {old['param']} does not end with gc_rank")
    res = {k: v for k, v in old.items() if k not in ("param", "fid", "best", "values")}
    res.update(param=old["param"] + ",gc_s_min", values=f"{old.get('values', '')} x gc_s_min 0 (seeded from {src})",
               fid={}, best={})
    for nfe, d in old["fid"].items():
        new = {}
        for k, fid in d.items():                       # s_min = 0 first: ties keep the unrestricted sampler
            new[key([float(v) for v in k.split(",")] + [0.0])] = fid
        for k, fid in d.items():
            vals = [float(v) for v in k.split(",")]
            if vals[-1] < 0:
                for s in smins:
                    new[key(vals + [s])] = fid
        res["fid"][nfe] = new
        best = min(new.items(), key=lambda kv: kv[1])[0]
        res["best"][nfe] = [float(v) for v in best.split(",")]
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, out)
    print(f"{out}: seeded {sum(len(d) for d in res['fid'].values())} candidates from {src}")


def needs_run(path, nfe):
    with open(path) as f:
        best = json.load(f)["best"][str(nfe)]
    return best[-2] >= 0 and best[-1] > 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--smins", default="0.1,1,5")
    p.add_argument("--needs-run", type=int, default=None, metavar="NFE")
    a = p.parse_args()
    if a.needs_run is not None:
        sys.exit(0 if needs_run(a.files[0], a.needs_run) else 1)
    src, out = a.files
    if os.path.exists(out):
        print(f"{out} exists")
        return
    seed(src, out, [float(v) for v in a.smins.split(",")])


if __name__ == "__main__":
    main()
