"""Improved precision and recall (Kynkaanniemi et al., 2019) in LeNet features for the samples of mnist_gg.py (CPU).

Reference: five random subsets of the test set, each as large as the generated set; radii of the k-NN balls with k = 3.
  python mnist_pr.py --json runs/mnist/gg_v_seed1.json
"""
import argparse, json
import torch

import mnist_lib as ml
from mnist_gg import part_files


def radii(F, k):
    return torch.cdist(F, F).kthvalue(k + 1, dim=1).values                # k-th neighbour, excluding the point itself


def precision_recall(Fr, Fg, k):
    rr, rg = radii(Fr, k), radii(Fg, k); d = torch.cdist(Fg, Fr)
    prec = (d <= rr[None, :]).any(1).float().mean().item()                # generated point inside a ball of a real point
    rec = (d.T <= rg[None, :]).any(1).float().mean().item()               # real point inside a ball of a generated point
    return prec, rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--json", required=True)
    p.add_argument("--k", type=int, default=3); p.add_argument("--reps", type=int, default=5); a = p.parse_args()
    clf = ml.load_classifier("cpu"); Fte = ml.feats(clf, ml.load_mnist("test")[0], "cpu")
    res = json.load(open(a.json))
    for key in res:
        X = torch.cat([torch.load(f, weights_only=True) for f in part_files(a.json, key)]).float()
        Fg = ml.feats(clf, X, "cpu"); g = torch.Generator().manual_seed(0); ps, rs = [], []
        for _ in range(a.reps):
            idx = torch.randperm(len(Fte), generator=g)[:len(Fg)]
            pp, rr = precision_recall(Fte[idx], Fg, a.k); ps.append(pp); rs.append(rr)
        res[key].update(precision=sum(ps) / len(ps), recall=sum(rs) / len(rs))
        print(f"{key:90s} FD {res[key]['fd']:6.2f}  P {res[key]['precision']:.3f}  R {res[key]['recall']:.3f}", flush=True)
    json.dump(res, open(a.json, "w"), indent=1)
