"""Paired bootstrap of FID differences on CIFAR-10 (CPU only; uses the Inception features cached by cifar_fid.py).

All configurations at one step budget share their initial noise (image k of every configuration starts from the same noise),
so one bootstrap index set is applied to every configuration and the differences are paired.  FID uses
tr sqrt(S_r^1/2 S_g S_r^1/2) with a fixed reference (10k test images), which needs one symmetric eigenvalue solve per FID.

  python -I cifar_boot.py --reps 60 [--only s5 s10 s20]      (adds to runs/cifar/boot.json)
"""
import argparse, json, os, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs", "cifar"); S = os.path.join(R, "samples")
DATA = os.path.join(HERE, "..", "data", "cifar10")
CONF = {
    "s5": ["base_S5_skipquad_n2000_seed0_solverdpm2m", "base_S5_skipquad_n2000_seed0_solvergc2",
           "gauss_sched0.1-0.7-0.1_S5_skipquad_n2000_seed0_solvergc2", "gauss_sched0.1-0.7-0.1_S5_skipquad_n2000_seed0_solvergc2_initgauss"],
    "s10": ["base_S10_skipquad_n2000_seed0", "gauss_sched0.1-0.7-0.1_S10_skipquad_n2000_seed0", "mean_sched0.1-0.7-0.1_S10_skipquad_n2000_seed0",
            "base_S10_skipquad_n2000_seed0_solverge", "base_S10_skipquad_n2000_seed0_solverdpm2m", "base_S10_skipquad_n2000_seed0_solverge2m",
            "base_S10_skipquad_n2000_seed0_solvergc2", "base_S10_skipquad_n2000_seed0_solvergc2_basisdct",
            "gauss_sched0.1-0.7-0.1_S10_skipquad_n2000_seed0_solvergc2", "gauss_sched0.1-0.7-0.2_S10_skipquad_n2000_seed0_solvergc2",
            "base_S10_skipquad_n2000_seed0_solvergc1", "mean_sched0.1-0.7-0.1_S10_skipquad_n2000_seed0_solvergc2"],
    "s20": ["base_S20_skipquad_n1000_seed0_solverdpm2m", "gauss_sched0.1-0.7-0.1_S20_skipquad_n1000_seed0_solvergc2"],
}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=100); p.add_argument("--only", nargs="*", default=list(CONF)); a = p.parse_args()
    torch.set_num_threads(4); t0 = time.time()
    Fr = torch.from_numpy(np.concatenate([np.load(os.path.join(DATA, f"incep_test_{c}.npy")) for c in range(2)])).double()
    mr = Fr.mean(0); Sr = torch.cov(Fr.T); e, V = torch.linalg.eigh(Sr); W = (V * e.clamp_min(0).sqrt()) @ V.T; trr = Sr.trace()

    def fid(F):
        m = F.mean(0); Sg = torch.cov(F.T)
        ev = torch.linalg.eigvalsh(W @ Sg @ W).clamp_min(0)
        return float(((m - mr) ** 2).sum() + trr + Sg.trace() - 2 * ev.sqrt().sum())

    fp = os.path.join(R, "boot.json"); out = json.load(open(fp)) if os.path.exists(fp) else {}
    for stem in a.only:
        names = CONF[stem]
        F = {n: torch.from_numpy(np.load(os.path.join(S, f"{stem}__{n}__incep.npy"))).double() for n in names}
        n = len(next(iter(F.values()))); g = torch.Generator().manual_seed(0)
        full = {k: fid(v) for k, v in F.items()}
        B = {k: [] for k in names}
        for r in range(a.reps):
            idx = torch.randint(0, n, (n,), generator=g)
            for k in names: B[k].append(fid(F[k][idx]))
        out[stem] = {"fid": full, "boot": B}
        print(f"{stem}: n={n}  {time.time() - t0:.0f}s", flush=True)
        for k in names: print(f"   {full[k]:7.2f}  boot sd {np.std(B[k]):.2f}   {k}", flush=True)
        json.dump(out, open(fp, "w"))


if __name__ == "__main__":
    main()
