"""Per-eigendirection variance of generated CIFAR-10 samples versus the Gaussian theory (CPU only).

For each saved sample set: z = U^T (x - mu); ratio_i = Var(z_i) / lam_i, averaged within log-spaced eigenvalue bins.
Theory for Gaussian data (y = x / sqrt(abar), s = sqrt((1-abar)/abar)), starting from x ~ N(0, I) at the first time s0:
  start factor  (1 + s0^2) / (lam + s0^2)            (N(0,I) start instead of the exact marginal)
  DDIM step     z' = z (lam + s1 s2) / (lam + s1^2)  ;  exact flow  z' = z sqrt((lam + s2^2) / (lam + s1^2))
  DPM-Solver++(2M): the same two-term recurrence as the sampler, applied to the scalar z of each eigendirection
  last step     output D = mu + z lam / (lam + s^2)
  python -I cifar_spec.py
"""
import glob, json, math, os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data")
G = torch.load(os.path.join(DATA, "cifar10", "gauss.pt"), weights_only=True)
mu, lam, U = G["mu"].double().flatten(), G["lam"].double(), G["U"].double()
abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)


def quad(S): return sorted(set(int(v) for v in (torch.linspace(0, math.sqrt(800), S, dtype=torch.float64) ** 2)))


def theory(S, solver):
    seq = quad(S); s = [math.sqrt((1 - abar[i]) / abar[i]) for i in reversed(seq)]
    f = torch.ones_like(lam); fp = None; lp = None
    for k in range(len(s) - 1):
        s1, s2 = s[k], s[k + 1]
        if solver == "dpm2m":                                   # DPM-Solver++(2M) on Gaussian data: z' = a z + (1-a)(c1 g1 z - c0 g0 z_prev)
            a = s2 / s1; lb = -math.log(s1); h = math.log(s1 / s2); g1 = lam / (lam + s1 ** 2)
            if fp is None: fn = f * (a + (1 - a) * g1)
            else:
                r = (lb - lp) / h; c1, c0 = 1 + 1 / (2 * r), 1 / (2 * r)
                fn = a * f + (1 - a) * (c1 * g1 * f - c0 * g0 * fp)
            fp, f, lp, g0 = f, fn, lb, g1
        elif solver == "gc2mean":                               # GC-2M with mean guidance (w = 0.1 on t in [0.1, 0.7]): guided D - mu = (1+w) g z
            a = s2 / s1; lb = -math.log(s1); h = math.log(s1 / s2); g1 = lam / (lam + s1 ** 2)
            w1 = 0.1 if 0.1 <= 1 / (1 + s1) <= 0.7 else 0.0; phi = ((lam + s2 ** 2) / (lam + s1 ** 2)).sqrt()
            if fp is None: fn = a * f + (1 - a) * (1 + w1) * g1 * f + (phi - a - (1 - a) * g1) * f
            else:
                r = (lb - lp) / h; c1, c0 = 1 + 1 / (2 * r), 1 / (2 * r)
                ghat = c1 * g1 - c0 * lam / ((lam + s0 ** 2) * (lam + s1 ** 2)).sqrt()
                fn = a * f + (1 - a) * (c1 * (1 + w1) * g1 * f - c0 * (1 + w0) * g0 * fp) + (phi - a - (1 - a) * ghat) * f
            fp, f, lp, g0, w0, s0 = f, fn, lb, g1, w1, s1
        else:
            f = f * ((lam + s1 * s2) / (lam + s1 ** 2) if solver == "ddim" else ((lam + s2 ** 2) / (lam + s1 ** 2)).sqrt())
    f = f * lam / (lam + s[-1] ** 2)                            # final output D at the last time
    return (1 + s[0] ** 2) * f ** 2 / lam                       # Var(z_start) = 1 + s0^2 for x ~ N(0, I); ratio to lam


def ratios(X):
    z = ((X.double() / 127.5 - 1).flatten(1) - mu) @ U
    return z.var(0) / lam


def main():
    order = lam.argsort(descending=True); keep = order[:1024]          # top 1024 directions (lam > ~1e-2)
    edges = torch.logspace(math.log10(float(lam[keep].min())), math.log10(float(lam.max())) + 1e-9, 9)
    def binned(r):
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (lam >= a) & (lam < b); out.append(float(r[m].mean()) if m.any() else float("nan"))
        return out
    res = {"bin_lo": edges[:-1].tolist(), "bin_hi": edges[1:].tolist()}
    sd = os.path.join(HERE, "runs", "cifar", "samples")
    sets = {"DDIM-10": "s10__base_S10_skipquad_n2000_seed0__part*.pt", "GE-10": "s10__base_S10_skipquad_n2000_seed0_solverge__part*.pt",
            "DPM++2M-10": "s10__base_S10_skipquad_n2000_seed0_solverdpm2m__part*.pt", "GC-10": "s10__base_S10_skipquad_n2000_seed0_solvergc2__part*.pt", "DDIM+GC-10": "s10__base_S10_skipquad_n2000_seed0_solvergc1__part*.pt",
            "GC+mean-10": "s10__mean_sched0.1-0.7-0.1_S10_skipquad_n2000_seed0_solvergc2__part*.pt", "GC+GG-10": "s10__gauss_sched0.1-0.7-0.1_S10_skipquad_n2000_seed0_solvergc2__part*.pt",
            "DPM++2M-5": "s5__base_S5_skipquad_n2000_seed0_solverdpm2m__part*.pt", "GC-5": "s5__base_S5_skipquad_n2000_seed0_solvergc2__part*.pt"}
    test = torch.from_numpy(np.load(os.path.join(DATA, "cifar10", "cifar_u8.npz"))["test"][:2000]).permute(0, 3, 1, 2)
    res["test (real)"] = binned(ratios(test))
    for name, pat in sets.items():
        fps = sorted(glob.glob(os.path.join(sd, pat)))
        if fps: res[name] = binned(ratios(torch.cat([torch.load(f, weights_only=True) for f in fps])))
    for S in [5, 10]:
        res[f"theory DDIM-{S}"] = binned(theory(S, "ddim")); res[f"theory exact-{S}"] = binned(theory(S, "exact"))
        res[f"theory DPM++2M-{S}"] = binned(theory(S, "dpm2m")); res[f"theory GC+mean-{S}"] = binned(theory(S, "gc2mean"))
    json.dump(res, open(os.path.join(HERE, "runs", "cifar", "spectrum.json"), "w"), indent=1)
    print("bins (lam):", " ".join(f"{a:.2g}-{b:.2g}" for a, b in zip(res["bin_lo"], res["bin_hi"])))
    for k, v in res.items():
        if k.startswith("bin"): continue
        print(f"{k:16s}", " ".join(f"{x:5.2f}" for x in v))


if __name__ == "__main__":
    main()
