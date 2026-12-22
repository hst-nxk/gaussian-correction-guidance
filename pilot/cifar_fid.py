"""FID and improved precision / recall (k = 3) for the cifar_gg.py samples, in the standard Inception-v3 pool feature space
(the TF-ported TorchScript network used by StyleGAN2-ADA / clean-fid: data/fid/inception-2015-12-05.pt).
Reference: the 10k held-out CIFAR-10 test images (features cached once; the Gaussian weak model is fitted on the training set, so
a held-out reference cannot reward copying training statistics).  Precision / recall: R random test subsets with as many images
as the generated set.  Thermal guard on every Inception batch.

  python -I cifar_fid.py --json runs/cifar/gg.json
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
from scipy import linalg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from thermal import Thermal     # noqa: E402

DATA = os.path.join(HERE, "..", "data")


@torch.no_grad()
def feats(net, X, TH, bs=50):
    out = []
    for b in range(0, len(X), bs):
        t0 = time.time()
        out.append(net(X[b:b + bs].cuda(), return_features=True).float().cpu())
        torch.cuda.synchronize(); TH.step(time.time() - t0, torch.cuda.synchronize)
    return torch.cat(out)


def ref_feats(net, TH, budget, T0):
    """Inception features of the 10k test images, in 2 cached chunks (float16)."""
    Xtr = torch.from_numpy(np.load(os.path.join(DATA, "cifar10", "cifar_u8.npz"))["test"]).permute(0, 3, 1, 2).contiguous()
    F = []
    for c in range(2):
        fp = os.path.join(DATA, "cifar10", f"incep_test_{c}.npy")
        if not os.path.exists(fp):
            if time.time() - T0 > budget: return None
            np.save(fp, feats(net, Xtr[5000 * c:5000 * (c + 1)], TH).half().numpy()); print(f"test chunk {c} done, {TH.temp}C", flush=True)
        F.append(torch.from_numpy(np.load(fp)).double())
    return torch.cat(F)


def fid(m1, s1, m2, s2):
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False); covmean = covmean.real
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def radii(F, k):
    return torch.cdist(F, F).kthvalue(k + 1, dim=1).values


def pr(Fr, Fg, k=3):
    rr, rg = radii(Fr, k), radii(Fg, k); d = torch.cdist(Fg, Fr)
    return (d <= rr[None, :]).any(1).float().mean().item(), (d.T <= rg[None, :]).any(1).float().mean().item()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--json", required=True); p.add_argument("--k", type=int, default=3); p.add_argument("--reps", type=int, default=5)
    p.add_argument("--budget", type=float, default=480)
    p.add_argument("--maxt", type=int, default=66); p.add_argument("--resume_t", type=int, default=61); p.add_argument("--duty", type=float, default=0.35)
    a = p.parse_args(); T0 = time.time(); torch.set_num_threads(4)
    net = torch.jit.load(os.path.join(DATA, "fid", "inception-2015-12-05.pt")).eval().cuda()
    TH = Thermal(a.maxt, a.resume_t, a.duty)
    try:
        Ftr = ref_feats(net, TH, a.budget, T0)
        if Ftr is None: print("BUDGET REACHED while caching reference features; rerun"); return
        mtr, str_ = Ftr.mean(0).numpy(), np.cov(Ftr.numpy(), rowvar=False)
        res = json.load(open(a.json)); sdir = os.path.join(os.path.dirname(os.path.abspath(a.json)), "samples")
        stem = os.path.basename(a.json).replace(".json", "")
        for key in res:
            if "fid" in res[key]: continue
            fn = key.replace(" ", "_").replace(":", "-").replace(";", "+").replace("=", "")
            fps = sorted(glob.glob(os.path.join(sdir, f"{stem}__{fn}__part*.pt")))
            X = torch.cat([torch.load(f, weights_only=True) for f in fps])
            fp = os.path.join(sdir, f"{stem}__{fn}__incep.npy")
            if not os.path.exists(fp):
                if time.time() - T0 > a.budget: print("BUDGET REACHED; rerun"); break
                np.save(fp, feats(net, X, TH).numpy())
            Fg = torch.from_numpy(np.load(fp)).double()
            g = torch.Generator().manual_seed(0); ps, rs = [], []
            for _ in range(a.reps):
                idx = torch.randperm(len(Ftr), generator=g)[:len(Fg)]; pp, rr = pr(Ftr[idx], Fg, a.k); ps.append(pp); rs.append(rr)
            res[key].update({"fid": fid(Fg.mean(0).numpy(), np.cov(Fg.numpy(), rowvar=False), mtr, str_), "n_eval": len(Fg),
                             "precision": float(np.mean(ps)), "recall": float(np.mean(rs)),
                             "pix_std": float((X.float() / 127.5 - 1).std())})
            json.dump(res, open(a.json, "w"), indent=1)
            print(f"{key}: FID {res[key]['fid']:.2f}  P {res[key]['precision']:.3f}  R {res[key]['recall']:.3f}  std {res[key]['pix_std']:.4f}", flush=True)
    finally:
        TH.close()


if __name__ == "__main__":
    main()
