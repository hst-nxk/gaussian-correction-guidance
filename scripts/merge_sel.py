"""Join finished held-out selections over different candidates into one, without new evaluations.

    python scripts/merge_sel.py OUT.json --params grid_choice,arex_rho --add OLD.json grid_choice=0 --add NEW.json
Each --add names a selection of select_rho.py and the values of the parameters it kept fixed.  OUT lists the candidates
of all of them under --params and selects the best one for every NFE that all of them cover; sample.py --select-from OUT
sets every parameter.  --keep gc_rank=-1 selects among the candidates with this value only (-1: the solver without GC).
Used by protocol/64_baseline_settings.sh, which adds time steps to the candidates of AREX and of GC-R."""
import argparse
import json
import os


def merge(parts, params, keep=None):
    """parts: [(selection, {fixed parameter: value})]; params: parameter names of the result, in this order;
    keep: {parameter: value} that a candidate must have."""
    if len({sel.get("n_sel") for sel, _ in parts}) != 1:
        raise SystemExit("the selections use different numbers of held-out samples")
    first = parts[0][0]
    res = {"param": ",".join(params), "best": {}, "fid": {}, "n_sel": first.get("n_sel"), "solver": first.get("solver"),
           "values": " + ".join(f"{sel.get('values', '')} {fixed or ''}".strip() for sel, fixed in parts)}
    for nfe in first["fid"]:
        if not all(nfe in sel["fid"] for sel, _ in parts):
            continue
        cand = {}
        for sel, fixed in parts:
            names = sel["param"].split(",")
            for key, fid in sel["fid"][nfe].items():
                val = {**dict(zip(names, map(float, key.split(",")))), **{k: float(v) for k, v in fixed.items()}}
                if set(val) != set(params):
                    raise SystemExit(f"{sorted(val)} does not match {sorted(params)}")
                if any(val[k] != float(v) for k, v in (keep or {}).items()):
                    continue
                cand[",".join(f"{val[p]:g}" for p in params)] = fid
        if not cand:
            raise SystemExit(f"NFE {nfe}: no candidate with {keep}")
        res["fid"][nfe] = cand
        best = min(cand.items(), key=lambda kv: kv[1])[0]
        res["best"][nfe] = [float(v) for v in best.split(",")]
    if not res["best"]:
        raise SystemExit("the selections have no NFE in common")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--params", required=True, help="parameter names of the result, comma-separated")
    p.add_argument("--add", nargs="+", action="append", required=True, metavar=("FILE", "name=value"),
                   help="a selection and the values of the parameters it kept fixed")
    p.add_argument("--keep", nargs="+", default=[], metavar="name=value", help="only the candidates with these values")
    a = p.parse_args()
    parts = []
    for path, *fixed in a.add:
        with open(path) as f:
            parts.append((json.load(f), dict(x.split("=", 1) for x in fixed)))
    res = merge(parts, a.params.split(","), dict(x.split("=", 1) for x in a.keep))
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, a.out)
    print(f"{a.out}: {res['best']}")


if __name__ == "__main__":
    main()
