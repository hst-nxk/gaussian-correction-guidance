#!/usr/bin/env python
"""Per-direction gain of GC in the local error of DPM-Solver++ (paper App. F, identity after Prop. 4.3).

At step k, with the state and the history on the exact flow y of the network (a fine reference solve through the
solver's nodes), let e be the local error of the base solver and d its local error on the Gaussian part (with the
surrogate history, d is the correction F_k - S^G_k that GC adds).  The local error of GC is e - d (Prop. A.1(i)), so
correcting eigendirection i lowers the squared local error by

    gain_i = e_i^2 - (e_i - d_i)^2 = d_i (2 e_i - d_i).

The script reports per step and per bin of eigen-indices (largest eigenvalue first), summed over the coordinates of
the bin and averaged over the seeds:  E|e_b|^2 (base),  E|e_b - d_b|^2 (GC)  and  G_b = their difference.  It also
reports the cumulative gain of correcting the R leading directions, sum_{i<=R} gain_i, for R/d in --fractions, which
is the local-error analogue of the held-out selection of R.

  python scripts/local_gain.py --model edm-cifar10-uncond-vp --stats stats/cifar10.pt --solver dpmpp2m --nfe 10 \\
      --seeds 2000000-2000499 --out runs/full/local_gain/uvp/dpmpp2m_nfe10.json
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import solvers  # noqa: E402

ORDERS = {"ddim": 1, "dpmpp2m": 2, "dpmpp3m": 3}


def fine_reference(den, y0, nodes, sub):
    """States and denoiser outputs on the exact flow at `nodes` (all > 0), from DPM-Solver++(3M) with `sub` log-uniform
    substeps per interval.  Returns lists ys, Ds with ys[0] = y0."""
    fine = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        fine += [a * (b / a) ** (j / sub) for j in range(sub)]
    fine.append(nodes[-1])
    calls = []                                      # (y, D) at the coarse nodes only: every sub-th evaluation
    count = [0]

    def rec(y, s):
        D = den(y, s)
        if count[0] % sub == 0:
            calls.append((y, D))
        count[0] += 1
        return D

    yK = solvers.dpmpp3m(rec, y0, fine)
    ys = [calls[k][0] for k in range(len(nodes) - 1)] + [yK]
    Ds = [calls[k][1] for k in range(len(nodes) - 1)] + [den(yK, nodes[-1])]
    return ys, Ds


def local_errors(den, y0, sig, G, centers, order, sub=128, check=False):
    """Per step k with sig[k+1] > 0: (s_k, e, d, r), the local errors of DPM-Solver++ of the given order on the network
    and on its Gaussian part, from the state and history on the reference flow (lower orders at the start and end as
    in solvers.dpmpp).  With check=True, r estimates the error of the reference at s_{k+1} from a second solve with
    sub/2 substeps (the reference converges at order 2, so r = (y_sub - y_sub/2) / 3); otherwise r is None."""
    N = len(sig) - 1
    nodes = [float(s) for s in sig if s > 0]
    ys, Ds = fine_reference(den, y0, nodes, sub)
    yh = fine_reference(den, y0, nodes, sub // 2)[0] if check else None
    out, hist = [], []
    for k in range(len(nodes) - 1):
        s, sn = nodes[k], nodes[k + 1]
        hist = (hist + [(s, Ds[k])])[-3:]
        p = solvers._lower_order(order, k, N, len(hist))
        h = math.log(s / sn)
        hs = [math.log(hist[-2 - j][0] / hist[-1 - j][0]) for j in range(p - 1)]
        cb = solvers.Combo()
        cb.add(sn / s, ys[k], "y", s)
        for j, cj in enumerate(solvers._dpmpp_coefs(p, h, hs)):
            cb.add(cj, hist[-1 - j][1], "D", hist[-1 - j][0])
        gc = solvers.GC(G, centers)
        gc.anchor(ys[k], s)
        d = gc.correct(cb.val, cb.terms, sn) - cb.val
        out.append((s, ys[k + 1] - cb.val, d, (ys[k + 1] - yh[k + 1]) / 3 if check else None))
    return out


class Accumulator:
    def __init__(self, G, nbins, fractions):
        m = G.lam.numel()
        self.G = G
        self.edges = [b * m // nbins for b in range(nbins + 1)]
        self.Rs = [max(1, int(round(f * m))) for f in fractions]
        self.rows = {}
        self.n = 0

    def add(self, steps, n):
        self.n += n
        for k, (s, e, d, rerr) in enumerate(steps):
            ze = self.G.fwd(e).to(torch.float64)
            zd = self.G.fwd(d).to(torch.float64)
            gain = (zd * (2 * ze - zd)).sum(0)                     # per coordinate, summed over the batch
            r = self.rows.setdefault(k, {"s": s, "base": 0.0, "gc": 0.0, "gain_coord": 0.0, "ref": 0.0})
            if rerr is not None:
                r["ref"] = r["ref"] + self.G.fwd(rerr).to(torch.float64).pow(2).sum(0).cpu()
            r["base"] = r["base"] + ze.pow(2).sum(0).cpu()
            r["gc"] = r["gc"] + (ze - zd).pow(2).sum(0).cpu()
            r["gain_coord"] = r["gain_coord"] + gain.cpu()

    def result(self):
        rows = []
        tot = None
        for k in sorted(self.rows):
            r = self.rows[k]
            g = r["gain_coord"] / self.n
            tot = g if tot is None else tot + g
            b = lambda v: [float(v[a:c].sum()) / self.n for a, c in zip(self.edges[:-1], self.edges[1:])]  # noqa: E731
            cum = torch.cumsum(g, 0)
            rows.append({"k": k, "s": r["s"], "base": b(r["base"]), "gc": b(r["gc"]), "gain": b(r["gain_coord"]),
                         "cum_gain": [float(cum[R - 1]) for R in self.Rs],
                         "ref": b(r["ref"]) if torch.is_tensor(r["ref"]) else None,
                         "base_total": float(r["base"].sum()) / self.n})
        cum = torch.cumsum(tot, 0)
        return rows, [float(cum[R - 1]) for R in self.Rs]


def run_batches(model, method, G, gnet, labels_mode, profile, alpha, seeds, batch, acc, sub, check):
    """Draw the initial noise of each batch as sampling.Sampler does and accumulate the local errors."""
    from gcgg import sampling
    sampler = sampling.Sampler(model, method, G, gnet, labels_mode, profile, alpha)
    for i in range(0, len(seeds), batch):
        sb = seeds[i:i + batch]
        rnd = sampling.StackedRandomGenerator(model.device, sb)
        xi = rnd.randn([len(sb), *model.shape], device=model.device).reshape(len(sb), -1).to(torch.float64)
        labels = sampling.make_labels(model, sb, rnd, labels_mode)
        centers = sampling.make_centers(G, labels, len(sb), method.center, 0.0)
        den = sampling.Guided(model, labels, method.terms, G, centers, gnet)
        with torch.no_grad():
            y0 = sampler.initial(xi, centers)
            acc.add(local_errors(den, y0, sampler.sig, G, centers, ORDERS[method.solver], sub, check=check), len(sb))


def main():
    from gcgg import cli, sampling, utils
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    o = p.add_argument_group("run")
    o.add_argument("--seeds", default="2000000-2000499", help="disjoint from the FID and selection seeds")
    o.add_argument("--batch", type=int, default=250)
    o.add_argument("--nbins", type=int, default=8)
    o.add_argument("--sub", type=int, default=128, help="substeps per interval of the reference solve")
    o.add_argument("--no-check", action="store_true", help="skip the estimate of the reference error (sub/2 solve)")
    o.add_argument("--fractions", default="0.01,0.03,0.1,0.3,1")
    o.add_argument("--out", required=True)
    o.add_argument("--skip-existing", action="store_true")
    a = p.parse_args()
    if a.skip_existing and os.path.isfile(a.out):
        print(f"{a.out} exists, skipping")
        return
    device = utils.pick_device(0)
    utils.setup_torch()
    seeds = utils.parse_range(a.seeds)
    method = cli.method_from_args(a)
    if method.solver not in ORDERS or method.gc or method.terms:
        raise ValueError("the diagnostic runs on DDIM or DPM-Solver++(2M)/(3M) without GC or guidance")
    model, G, gnet, profile, alpha = cli.load_from_args(a, device)
    if G is None or G.kind != "full":
        raise ValueError("needs the full Gaussian model (--stats, --gauss full): bins assume sorted eigenvalues")
    fr = [float(x) for x in a.fractions.split(",")]
    acc = Accumulator(G, a.nbins, fr)
    run_batches(model, method, G, gnet, a.labels, profile, alpha, seeds, a.batch, acc, a.sub, not a.no_check)
    rows, total = acc.result()
    lam = G.lam.to(torch.float64).cpu()
    e = acc.edges
    out = {"model": model.name, "solver": method.solver, "nfe": method.nfe, "n": acc.n, "sub": a.sub,
           "nbins": a.nbins, "fractions": fr,
           "bins": [{"lam_hi": float(lam[x]), "lam_lo": float(lam[y - 1])} for x, y in zip(e[:-1], e[1:])],
           "steps": rows, "cum_gain_total": total, "args": vars(a)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for r in rows:
        rel = " ".join(f"{g / max(b, 1e-30):+.2f}" for g, b in zip(r["gain"], r["base"]))
        ref = "" if r["ref"] is None else f"  ref/base {sum(r['ref']) / max(r['base_total'], 1e-30):.1e}"
        print(f"k={r['k']} s={r['s']:.3g}  G_b/E|e_b|^2 [{rel}]{ref}")
    print("cumulative gain of the R leading directions (summed over steps):",
          " ".join(f"{f:g}:{v:.3e}" for f, v in zip(fr, total)))


if __name__ == "__main__":
    main()
