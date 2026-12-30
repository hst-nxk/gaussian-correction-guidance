#!/usr/bin/env python
"""Held-out selection of a method parameter per NFE by the FID of n_sel samples on seeds disjoint from the
evaluation seeds.  The default is the AREX node position rho (the official protocol: CIFAR-10 n_sel = 10k, SiT
n_sel = 2.5k), which writes {"rho": {nfe: rho}, ...} for sample.py --arex-rho-from.  With --param P --values ...
any method option is selected the same way (teleportation level, CAS first-step variance, ...); the output
{"param": P, "best": {nfe: value}, "fid": ...} is read by sample.py --select-from.

  python scripts/select_rho.py --model cfm-cifar10-otcfm --stats stats/cifar10.pt --solver arex --arex-scheme ab2 \\
      --profile profiles/otcfm.pt --nfes 4,5,6,8,10,15,20 --rhos 0.05,0.1,0.2,0.35,0.5 \\
      --ref refs/cifar10.pt --out profiles/otcfm_rho_ab2.json
  python scripts/select_rho.py --model edm-cifar10-uncond-vp --stats stats/cifar10.pt --solver dpmpp2m \\
      --param teleport --values 2,5,10,20,40 --nfes 4,5,6,8,10,15,20 --ref refs/cifar10.pt --out profiles/uvp_tele.json
Any other method option (guidance, grid, AREX-C) is passed through unchanged."""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli, metrics, runner, utils  # noqa: E402
from gcgg.sampling import Sampler  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p, nfe_required=False)
    p.add_argument("--nfes", required=True)
    p.add_argument("--rhos", default="0.05,0.1,0.2,0.35,0.5")
    p.add_argument("--param", default="arex_rho", help="option(s) to select (attribute names of the parsed options; "
                                                       "several: comma-separated, searched jointly)")
    p.add_argument("--values", default="", help="candidate values of --param (default: --rhos); for several "
                                                "parameters one comma list per parameter, separated by ';'")
    p.add_argument("--sel-seeds", default="1000000-1009999")
    p.add_argument("--ref", required=True)
    p.add_argument("--inception", default="ckpt/inception-2015-12-05.pt")
    p.add_argument("--detector", default="inception", choices=["inception", "inception-pt"],
                   help="features of the FID (inception-pt: the SANA toolkit's, for SANA)")
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--out", required=True)
    p.add_argument("--extend", action="store_true",
                   help="--out, or the .part file of an interrupted selection, exists: evaluate only the candidates it "
                        "lacks and select again over all of them")
    a = p.parse_args()
    if a.param == "arex_rho":
        a.solver = "arex"
    params = a.param.split(",")
    for name in params:
        if not hasattr(a, name):
            raise SystemExit(f"unknown option {name}")
    lists = [[float(v) for v in part.split(",")] for part in (a.values or a.rhos).split(";")]
    if len(lists) != len(params):
        raise SystemExit(f"{len(params)} parameters but {len(lists)} value lists")
    values = list(itertools.product(*lists))
    key = lambda combo: str(combo[0] if len(combo) == 1 else ",".join(f"{v:g}" for v in combo))  # noqa: E731
    if a.extend and os.path.exists(a.out):
        with open(a.out) as f:
            done = json.load(f)["fid"]
        if all(key(c) in done.get(str(n), {}) for n in a.nfes.split(",") for c in values):
            print(f"{a.out}: every candidate already evaluated")
            return
    utils.setup_torch()
    device = utils.pick_device(0)
    ref = torch.load(a.ref, map_location="cpu", weights_only=False)[a.detector]
    mu_r, sg_r = np.asarray(ref["mu"], np.float64), np.asarray(ref["sigma"], np.float64)
    seeds = utils.parse_range(a.sel_seeds)
    a.nfe = 1
    model, G, gnet, profile, alpha = cli.load_from_args(a, device)
    inc = metrics.InceptionDetector(a.inception, device) if a.detector == "inception" else \
        runner.build_detectors(a.detector, a.inception, device)[0]
    res = {"param": a.param, "best": {}, "fid": {}, "n_sel": len(seeds), "solver": a.solver,
           "values": a.values or a.rhos, "nfes": a.nfes}
    part = a.out + ".part"      # progress; a.out itself appears only when every NFE is done, so that the
    #                             protocols' "[ -f out ] || select" never takes an interrupted selection for a
    #                             finished one.  Only --extend continues from it.
    prev = a.out if os.path.exists(a.out) else part
    if a.extend and os.path.exists(prev):
        with open(prev) as f:
            old = json.load(f)
        if old["param"] != a.param or old.get("n_sel") != len(seeds):
            raise SystemExit(f"{prev}: selected {old['param']} on {old.get('n_sel')} seeds, not {a.param} on "
                             f"{len(seeds)}")
        res["fid"] = old["fid"]
        if prev == a.out:
            res["values"] = old.get("values", "") + " + " + res["values"]
    if a.param == "arex_rho":
        res["rho"], res["scheme"] = res["best"], a.arex_scheme
    for nfe in [int(v) for v in a.nfes.split(",")]:
        res["fid"].setdefault(str(nfe), {})
        for combo in values:
            rho = key(combo)
            if rho in res["fid"][str(nfe)]:
                continue
            a.nfe, a.arex_rho_from, a.select_from = nfe, "", ""
            for name, v in zip(params, combo):
                cli.set_option(a, name, v)
            sampler = Sampler(model, cli.method_from_args(a), G, gnet, a.labels, profile, alpha)
            acc = metrics.StatsAccumulator(inc.dim, device)
            ok = True
            for i in range(0, len(seeds), a.batch):
                y, _, _ = sampler.sample(seeds[i:i + a.batch])
                if not torch.isfinite(y).all():
                    ok = False
                    break
                acc.add(inc.features(model.decode(y)))
            fid = float("inf")
            if ok:
                mu, sg = metrics.mu_sigma(acc.n, acc.s1.cpu(), acc.s2.cpu())
                fid = metrics.frechet_distance(mu, sg, mu_r, sg_r)
            res["fid"][str(nfe)][str(rho)] = fid
            utils.save_json(res, part)
            utils.log(f"NFE {nfe} {a.param} {rho}: FID({len(seeds)}) {fid:.3f}")
        best = min(res["fid"][str(nfe)].items(), key=lambda kv: kv[1])[0]
        res["best"][str(nfe)] = float(best) if len(params) == 1 else [float(v) for v in best.split(",")]
        utils.log(f"NFE {nfe}: {a.param} = {best}")
        utils.save_json(res, part)
    os.replace(part, a.out)
    utils.log(f"-> {a.out}")


if __name__ == "__main__":
    main()
