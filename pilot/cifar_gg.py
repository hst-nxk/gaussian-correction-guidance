"""Gaussian correction (GC) and Gaussian guidance (GG) on a pretrained, public DDPM: google/ddpm-cifar10-32 (Ho et al. 2020;
eps-prediction, linear betas, 1000 training steps). Every sample is saved (uint8) for FID / precision / recall (cifar_fid.py).
Thermal guard on every network call (--maxt / --resume_t / --duty; defaults 66 / 61 / 0.35 with micro-batch --mb 125).

Deterministic solvers (--solver); quadratic DDIM time steps, first step first order, the last evaluation returns D (NFE = --S):
  ddim : DDIM (= first-order DPM-Solver++)              dpm2m : DPM-Solver++(2M)
  gc1  : DDIM + GC                                      gc2   : DPM-Solver++(2M) + GC   (--basis full | dct)
  ge   : Gaussian exponential integrator (GE)           ge2m  : GE with the 2M extrapolation of the remainder
Commands for every row of the tables: README.md of this folder.

  D   = (x - sqrt(1-abar) eps) / sqrt(abar)                      network denoiser
  D_w = D + w(t) (D - B(x))                                      guided denoiser, B = weak model
  eps_w = (x - sqrt(abar) D_w) / sqrt(1-abar);  x' = sqrt(abar') D_w + sqrt(1-abar') eps_w

Time map: x / sqrt(abar) = x0 + s eps with s = sqrt((1-abar)/abar).  The paper's flow-matching time is t = 1/(1+s), so
schedules "lo:hi:w" use the same t as the MNIST experiments ([0.1, 0.7] <=> s in [0.43, 9]).

  B = gauss     : Wiener denoiser of N(mu, Sigma) fitted to CIFAR-10 train, full covariance  mu + U diag(lam/(lam+s^2)) U^T (y - mu)
  B = gauss_dct : per-channel 2-D DCT, one 3x3 colour covariance per frequency (O(d C))
  B = mean      : the data mean (control: guidance away from a constant)

  python -I cifar_gg.py --out runs/cifar/s10.json --S 10 --sched none --solver gc2                     # GC, 10 NFE
  python -I cifar_gg.py --out runs/cifar/s10.json --S 10 --sched 0.1:0.7:0.1 --solver gc2              # GC + GG (w = 0.1)
"""
import argparse, json, math, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from thermal import Thermal     # noqa: E402

DATA = os.path.join(HERE, "..", "data")


def parse_sched(s):
    return [tuple(map(float, part.split(":"))) for part in s.split(";") if part.strip()]


def wt(segs, t):
    for lo, hi, w in segs:
        if lo <= t <= hi: return w
    return 0.0


def weak_model(kind, dev):
    G = torch.load(os.path.join(DATA, "cifar10", "gauss.pt"), weights_only=True)
    mu = G["mu"].to(dev)
    if kind == "mean":
        return lambda x, a: mu.expand_as(x)
    if kind == "gauss":
        lam, U = G["lam"].to(dev), G["U"].to(dev)
        def B(x, a):
            s2 = (1 - a) / a; y = (x / math.sqrt(a) - mu).flatten(1) @ U
            return mu + ((y * (lam / (lam + s2))) @ U.T).view_as(x)
        return B
    D, e, V = G["dct"].to(dev), G["dct_e"].to(dev), G["dct_V"].to(dev)      # (32,32), (32,32,3), (32,32,3,3)
    def B(x, a):
        s2 = (1 - a) / a; Y = (D @ (x / math.sqrt(a) - mu) @ D.T).permute(2, 3, 0, 1)                  # (32,32,n,3)
        Z = (Y @ V) * (e / (e + s2)).unsqueeze(2)                                                       # colour eigenbasis per frequency
        Y = (Z @ V.transpose(-1, -2)).permute(2, 3, 0, 1)
        return mu + D.T @ Y @ D
    return B


def timesteps(S, skip):
    if skip == "quad":     # DDIM paper's choice for CIFAR-10
        return sorted(set(int(v) for v in (torch.linspace(0, math.sqrt(800), S, dtype=torch.float64) ** 2)))
    return list(range(0, 1000, 1000 // S))


@torch.no_grad()
def sample(m, B, segs, n0, n1, dev, TH, S=50, skip="quad", bs=250, seed=0, abar=None, mb=125, solver="ddim", init="std", G=None, GB=None):
    """noise block j (bs images) uses seed 1000*seed + j, so every configuration sees the same noise; the block is
    integrated in micro-batches of mb images (shorter GPU bursts, smaller temperature overshoot; same result)."""
    seq = timesteps(S, skip); nxt = [-1] + seq[:-1]; out = []
    for b in range(n0, n1, bs):
        k = min(bs, n1 - b); g = torch.Generator(device=dev).manual_seed(1000 * seed + b // bs)
        X0 = torch.randn(k, 3, 32, 32, device=dev, generator=g)
        if init == "gauss":       # exact marginal of the Gaussian model at the first time: y ~ N(mu, Sigma + s^2 I), x = sqrt(abar) y
            mu, lam, U = G; a0 = float(abar[seq[-1]]); s0 = (1 - a0) / a0
            X0 = math.sqrt(a0) * (mu + (((X0.flatten(1) @ U) * (lam + s0).sqrt()) @ U.T).view_as(X0))
        for c in range(0, k, mb):
            if solver == "ge": out.append(integrate_ge(m, G, segs, X0[c:c + mb], seq, nxt, dev, TH, abar))
            elif solver in ("dpm2m", "ge2m"): out.append(integrate2(m, B, segs, X0[c:c + mb], seq, nxt, dev, TH, abar, G, solver == "ge2m"))
            elif solver in ("gc1", "gc2"): out.append(integrate_gc(m, B, segs, X0[c:c + mb], seq, nxt, dev, TH, abar, GB, int(solver[-1])))
            else: out.append(integrate(m, B, segs, X0[c:c + mb], seq, nxt, dev, TH, abar))
    return torch.cat(out)


class FullBasis:
    """eigenbasis of the full data covariance: z = U^T v (2 d^2 per round trip)."""
    def __init__(self, G):
        self.mu, self.lam, self.U = G[0].flatten(), G[1], G[2]
    def fwd(self, v): return v @ self.U
    def inv(self, z): return z @ self.U.T


class DCTBasis:
    """stationary approximation: per-channel 2-D DCT, then the eigenbasis of the 3x3 colour covariance at each frequency (O(d C))."""
    def __init__(self, Gd, dev):
        self.mu = Gd["mu"].to(dev).flatten(); self.D = Gd["dct"].to(dev); self.V = Gd["dct_V"].to(dev)    # (32,32), (32,32,3,3)
        self.lam = Gd["dct_e"].to(dev).flatten()                                                           # (u, v, c) order
    def fwd(self, v):
        n = len(v); Y = (self.D @ v.view(n, 3, 32, 32) @ self.D.T).permute(2, 3, 0, 1)                   # (32,32,n,3)
        return (Y @ self.V).permute(2, 0, 1, 3).reshape(n, -1)
    def inv(self, z):
        n = len(z); Y = (z.view(n, 32, 32, 3).permute(1, 2, 0, 3) @ self.V.transpose(-1, -2)).permute(2, 3, 0, 1)
        return (self.D.T @ Y @ self.D).reshape(n, -1)


def integrate_gc(m, B, segs, x, seq, nxt, dev, TH, abar, G, order):
    """Gaussian correction (GC) for DDIM (order 1) or DPM-Solver++(2M) (order 2), in y = x / sqrt(abar):
         y' = S(y; D-history) + E,   E = Flow_G(y) - S_G(y)
       S_G runs the same solver on the Gaussian surrogate along the surrogate's own exact trajectory through y, so E is a closed-form
       rescaling of z = U^T (y - mu) per eigendirection:
         E = U [ (Phi - a - (1-a) g) * z ],  a = s2/s1,  Phi = sqrt((lam+s2^2)/(lam+s1^2)),
         g = lam/(lam+s1^2)                                                      (order 1)
         g = (1+1/2r) lam/(lam+s1^2) - (1/2r) lam / sqrt((lam+s0^2)(lam+s1^2))   (order 2, r = h_{k-1}/h_k)
       Exact for Gaussian data for any number of steps; E -> 0 as lam -> 0 (plain solver).  GG (if w != 0) acts on D as usual.
       G is a basis object (FullBasis or DCTBasis) with .mu, .lam, .fwd, .inv."""
    lam, muf = G.lam, G.mu; k = len(x); prevD = None; lp = None; s0 = None
    y = x.flatten(1) / math.sqrt(float(abar[seq[-1]]))
    for i, j in zip(reversed(seq), reversed(nxt)):
        t0 = time.time(); a_ = float(abar[i]); an = float(abar[j]) if j >= 0 else 1.0; s1 = math.sqrt((1 - a_) / a_)
        xin = (math.sqrt(a_) * y).view(k, 3, 32, 32)
        with torch.autocast("cuda", dtype=torch.float16):
            eps = m(xin, torch.full((k,), i, device=dev)).sample
        D = y - s1 * eps.float().flatten(1); w = wt(segs, 1 / (1 + s1)); lb = -math.log(s1)
        if w != 0: D = D + w * (D - B(xin, a_).flatten(1))
        if j < 0:
            y = D
        else:
            s2 = math.sqrt((1 - an) / an); h = -math.log(s2) - lb; ra = s2 / s1
            phi = ((lam + s2 ** 2) / (lam + s1 ** 2)).sqrt()
            if prevD is None or order == 1:
                Dc = D; g = lam / (lam + s1 ** 2)
            else:
                r = (lb - lp) / h; c1, c0 = 1 + 1 / (2 * r), 1 / (2 * r)
                Dc = c1 * D - c0 * prevD; g = c1 * lam / (lam + s1 ** 2) - c0 * lam / ((lam + s0 ** 2) * (lam + s1 ** 2)).sqrt()
            z = G.fwd(y - muf)
            y = ra * y + (1 - ra) * Dc + G.inv(z * (phi - ra - (1 - ra) * g))
            prevD, lp, s0 = D, lb, s1
        torch.cuda.synchronize(); TH.step(time.time() - t0, torch.cuda.synchronize)
    return ((y.view(k, 3, 32, 32).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()


def integrate2(m, B, segs, x, seq, nxt, dev, TH, abar, G, ge):
    """Second-order multistep in y = x / sqrt(abar), s = sqrt((1-abar)/abar), lambda = -log s (first-order first and final step).
       ge=False: DPM-Solver++(2M):  y' = (s2/s1) y + (1 - s2/s1) Dc,          Dc = (1 + 1/2r) D_k - (1/2r) D_{k-1}
       ge=True : GE-2M:             z' = Phi z + Psi nc,                       nc = same extrapolation of the residual U^T (D_w - D_G)
       r = h_{k-1} / h_k (lambda increments).  GE-2M -> DPM-Solver++(2M) as lam -> 0 and is exact for Gaussian data."""
    mu, lam, U = G; k = len(x); muf = mu.flatten(); prev = None; lam_prev = None
    y = x.flatten(1) / math.sqrt(float(abar[seq[-1]]))
    for i, j in zip(reversed(seq), reversed(nxt)):
        t0 = time.time(); a = float(abar[i]); an = float(abar[j]) if j >= 0 else 1.0; s1 = math.sqrt((1 - a) / a)
        xin = (math.sqrt(a) * y).view(k, 3, 32, 32)
        with torch.autocast("cuda", dtype=torch.float16):
            eps = m(xin, torch.full((k,), i, device=dev)).sample
        D = y - s1 * eps.float().flatten(1); w = wt(segs, 1 / (1 + s1)); lb = -math.log(s1)
        if ge:
            z = (y - muf) @ U; zG = z * (lam / (lam + s1 ** 2)); q = ((D - muf) @ U - zG) * (1 + w)
        else:
            if w != 0: D = D + w * (D - B(xin, a).flatten(1))
            q = D
        if j < 0:
            y = muf + (zG + q) @ U.T if ge else q
        else:
            s2 = math.sqrt((1 - an) / an); h = -math.log(s2) - lb
            qc = q if prev is None else (1 + 1 / (2 * (lb - lam_prev) / h)) * q - (1 / (2 * (lb - lam_prev) / h)) * prev
            if ge:
                phi, psi = ge_coeffs(lam, s1, s2); y = muf + (phi * z + psi * qc) @ U.T
            else:
                y = (s2 / s1) * y + (1 - s2 / s1) * qc
        prev, lam_prev = q, lb
        torch.cuda.synchronize(); TH.step(time.time() - t0, torch.cuda.synchronize)
    return ((y.view(k, 3, 32, 32).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()


def ge_coeffs(lam, s1, s2):
    """Exact flow of the Gaussian part over [s2, s1] and exponential-integrator weight of a constant residual (float64).
    Phi = sqrt((lam+s2^2)/(lam+s1^2));  Psi = sqrt(lam+s2^2) (asinh(r/s2) - asinh(r/s1)) / r,  r = sqrt(lam)  (-> 1 - s2/s1 as lam -> 0)."""
    lam = lam.double(); r = lam.sqrt()
    phi = ((lam + s2 ** 2) / (lam + s1 ** 2)).sqrt()
    exact = (torch.asinh(r / s2) - torch.asinh(r / s1)) / r.clamp_min(1e-300)
    series = (1 / s2 - 1 / s1) - lam * (1 / s2 ** 3 - 1 / s1 ** 3) / 6
    psi = (lam + s2 ** 2).sqrt() * torch.where(r / s2 < 1e-4, series, exact)
    return phi.float(), psi.float()


def integrate_ge(m, G, segs, x, seq, nxt, dev, TH, abar):
    """Gaussian-exact (GE) step in y = x / sqrt(abar):  z = U^T (y - mu),  n = U^T (D_w - D_G) = (1 + w) U^T (D - D_G)
         z' = Phi * z + Psi * n                     (exact for the Gaussian part; residual held constant over the step)
       last step (abar' = 1): y' = D_w.  With lam -> 0 this is DDIM; for Gaussian data it is exact for any number of steps."""
    mu, lam, U = G; k = len(x); muf = mu.flatten()
    for i, j in zip(reversed(seq), reversed(nxt)):
        t0 = time.time(); a = float(abar[i]); an = float(abar[j]) if j >= 0 else 1.0
        with torch.autocast("cuda", dtype=torch.float16):
            eps = m(x, torch.full((k,), i, device=dev)).sample
        eps = eps.float(); s1 = math.sqrt((1 - a) / a); w = wt(segs, 1 / (1 + s1))
        D = ((x - math.sqrt(1 - a) * eps) / math.sqrt(a)).flatten(1)
        z = (x.flatten(1) / math.sqrt(a) - muf) @ U; zG = z * (lam / (lam + s1 ** 2))           # coordinates of y - mu and D_G - mu
        n = ((D - muf) @ U - zG) * (1 + w)                                                      # coordinates of the (guided) residual
        if j < 0:
            z = zG + n
            x = (muf + z @ U.T).view_as(x)
        else:
            s2 = math.sqrt((1 - an) / an); phi, psi = ge_coeffs(lam, s1, s2)
            x = math.sqrt(an) * (muf + (phi * z + psi * n) @ U.T).view_as(x)
        torch.cuda.synchronize(); TH.step(time.time() - t0, torch.cuda.synchronize)
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()


def integrate(m, B, segs, x, seq, nxt, dev, TH, abar):
    k = len(x)
    for i, j in zip(reversed(seq), reversed(nxt)):
        t0 = time.time(); a = float(abar[i]); an = float(abar[j]) if j >= 0 else 1.0
        with torch.autocast("cuda", dtype=torch.float16):
            eps = m(x, torch.full((k,), i, device=dev)).sample
        eps = eps.float(); D = (x - math.sqrt(1 - a) * eps) / math.sqrt(a)
        w = wt(segs, 1 / (1 + math.sqrt((1 - a) / a)))
        if w != 0:
            D = D + w * (D - B(x, a)); eps = (x - math.sqrt(a) * D) / math.sqrt(1 - a)
        x = math.sqrt(an) * D + math.sqrt(1 - an) * eps
        torch.cuda.synchronize(); TH.step(time.time() - t0, torch.cuda.synchronize)
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--bad", default="gauss", choices=["gauss", "gauss_dct", "mean"])
    p.add_argument("--sched", nargs="+", default=["0.1:0.7:0.25"], help="schedules; 'none' = unguided baseline")
    p.add_argument("--S", type=int, default=50); p.add_argument("--skip", default="quad", choices=["quad", "uniform"])
    p.add_argument("--n", type=int, default=2000); p.add_argument("--part_size", type=int, default=500); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=float, default=540, help="stop before starting a part that would not finish within this many seconds")
    p.add_argument("--mb", type=int, default=125, help="micro-batch (does not change the noise or the samples)")
    p.add_argument("--solver", default="ddim", choices=["ddim", "ge", "dpm2m", "ge2m", "gc1", "gc2"],
                   help="ge / ge2m = Gaussian-exact first / second-order multistep (guidance, if any, uses the full Gaussian); dpm2m = DPM-Solver++(2M)")
    p.add_argument("--init", default="std", choices=["std", "gauss"], help="gauss = start from the Gaussian model's exact marginal")
    p.add_argument("--basis", default="full", choices=["full", "dct"], help="Gaussian model used by gc1/gc2: full covariance or DCT x colour blocks")
    p.add_argument("--maxt", type=int, default=66); p.add_argument("--resume_t", type=int, default=61); p.add_argument("--duty", type=float, default=0.35)
    a = p.parse_args(); dev = "cuda"; T0 = time.time()
    from diffusers import UNet2DModel
    m = UNet2DModel.from_pretrained(os.path.join(DATA, "ddpm-cifar10-32"), use_safetensors=True).to(dev).eval()
    abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
    B = weak_model(a.bad, dev); TH = Thermal(a.maxt, a.resume_t, a.duty)
    Gd = torch.load(os.path.join(DATA, "cifar10", "gauss.pt"), weights_only=True); G = (Gd["mu"].to(dev), Gd["lam"].to(dev), Gd["U"].to(dev))
    if a.solver in ("ge", "ge2m"): a.bad = "gauss"
    GB = DCTBasis(Gd, dev) if a.basis == "dct" else FullBasis(G)
    print(f"start {TH.temp}C; timesteps {timesteps(a.S, a.skip)}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sdir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "samples"); os.makedirs(sdir, exist_ok=True)
    stem = os.path.basename(a.out).replace(".json", "")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    last = None; done_all = True
    try:
        for sc in a.sched:
            segs = [] if sc == "none" else parse_sched(sc)
            tag = f"{a.bad} sched={sc}" if any(w for _, _, w in segs) else "base"
            key = (f"{tag} S={a.S} skip={a.skip} n={a.n} seed={a.seed}" + (f" solver={a.solver}" if a.solver != "ddim" else "")
                   + (" init=gauss" if a.init == "gauss" else "") + (" basis=dct" if a.basis == "dct" and a.solver in ("gc1", "gc2") else ""))
            fn = key.replace(" ", "_").replace(":", "-").replace(";", "+").replace("=", "")
            for k in range((a.n + a.part_size - 1) // a.part_size):
                fp = os.path.join(sdir, f"{stem}__{fn}__part{k}.pt")
                if os.path.exists(fp): continue
                if last is not None and time.time() - T0 + 1.2 * last > a.budget:
                    done_all = False; break
                t1 = time.time()
                X = sample(m, B, segs, a.part_size * k, min(a.n, a.part_size * (k + 1)), dev, TH, S=a.S, skip=a.skip, seed=a.seed, abar=abar, mb=a.mb,
                           solver=a.solver, init=a.init, G=G, GB=GB)
                torch.save(X, fp); last = time.time() - t1
                print(f"{key} part{k}: {last:.0f}s, now {TH.temp}C, peak {TH.peak}C", flush=True)
            else:
                res[key] = {"parts": len(range((a.n + a.part_size - 1) // a.part_size))}; json.dump(res, open(a.out, "w"), indent=1)
                continue
            break
    finally:
        TH.close()
    print("ALL PARTS DONE" if done_all else "BUDGET REACHED, rerun the same command to continue", f"({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()
