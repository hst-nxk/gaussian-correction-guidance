"""Toy checks of the Gaussian correction (GC) on CPU (float64, a few seconds).

  (a) 8-d Gaussian data with eigenvalues 1e-3 ... 10^2.5 and the exact (Wiener) denoiser:
      variance of the samples along each eigendirection divided by the true eigenvalue (1 = exact).
  (b) 2-d mixture of two Gaussians (means (+-2, 0), isotropic variance 0.1) with its exact denoiser:
      within-mode variance along the bimodal axis and variance along the Gaussian axis (both 0.1 for the data).

Solvers in the variance-exploding form y = x + s*eps on the DDPM "quad" schedule used for CIFAR-10 (s from 25.7 to 0.01):
  ddim, dpm2m (DPM-Solver++(2M)), ge / ge2m (exponential integrator around the Gaussian part, App. B; a simplified AREX-type rule),
  gc1 / gc2 (DDIM / DPM-Solver++(2M) with the Gaussian correction, self-consistent surrogate history).
All solvers start from the exact Gaussian marginal N(mu, Sigma + s_max^2 I) and end with y = D(y, s_min).

  python toy_gc.py
"""
import math
import torch

torch.set_default_dtype(torch.float64)


def quad_s(S):
    ab = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000), 0)
    seq = sorted(set(int(v) for v in torch.linspace(0, math.sqrt(800), S) ** 2))
    return [math.sqrt((1 - ab[i]) / ab[i]) for i in reversed(seq)]


def ge_coeffs(lam, s1, s2):
    """Exact propagator Phi of the Gaussian part and weight Psi of a remainder held constant over [s2, s1]."""
    phi = ((lam + s2 ** 2) / (lam + s1 ** 2)).sqrt(); r = lam.sqrt()
    psi = torch.where(r / s2 < 1e-4, torch.full_like(lam, 1 - s2 / s1),
                      (lam + s2 ** 2).sqrt() * (torch.asinh(r / s2) - torch.asinh(r / s1)) / r.clamp_min(1e-300))
    return phi, psi


def sample(den, y, sched, solver, mu, lam, U):
    order = 2 if solver in ("dpm2m", "ge2m", "gc2") else 1
    prevD = prevq = None; lp = s0 = None
    for k in range(len(sched)):
        s1 = sched[k]; D = den(y, s1)
        if k == len(sched) - 1: return D                                         # final step: y = D(y, s_min)
        s2 = sched[k + 1]; lb, h = -math.log(s1), math.log(s1 / s2); a = s2 / s1
        z = (y - mu) @ U; g1 = lam / (lam + s1 ** 2)
        c1, c0 = 1.0, 0.0
        if order == 2 and prevD is not None:
            r = (lb - lp) / h; c1, c0 = 1 + 1 / (2 * r), 1 / (2 * r)
        if solver in ("ddim", "dpm2m", "gc1", "gc2"):
            Dc = c1 * D - c0 * prevD if c0 else D
            y_new = a * y + (1 - a) * Dc
            if solver in ("gc1", "gc2"):
                g = c1 * g1 - (c0 * lam / ((lam + s0 ** 2) * (lam + s1 ** 2)).sqrt() if c0 else 0)
                phi = ((lam + s2 ** 2) / (lam + s1 ** 2)).sqrt()
                y_new = y_new + (z * (phi - a - (1 - a) * g)) @ U.T
        else:                                                                    # ge / ge2m
            q = (D - mu) @ U - z * g1
            qc = c1 * q - c0 * prevq if c0 else q
            phi, psi = ge_coeffs(lam, s1, s2); y_new = mu + (phi * z + psi * qc) @ U.T
            prevq = q
        prevD, lp, s0 = D, lb, s1; y = y_new


def main():
    torch.manual_seed(0)
    solvers = ["ddim", "dpm2m", "ge", "ge2m", "gc1", "gc2"]
    d = 8; lam = torch.logspace(-3, 2.5, d); U = torch.linalg.qr(torch.randn(d, d))[0]; mu = torch.randn(d)
    den = lambda y, s: mu + ((y - mu) @ U * lam / (lam + s ** 2)) @ U.T
    print("(a) Gaussian data, Var(u_i^T x)/lambda_i for lambda =", [f"{v:.3g}" for v in lam.tolist()])
    for S in [5, 10]:
        sc = quad_s(S); y0 = mu + (torch.randn(200000, d) * (lam + sc[0] ** 2).sqrt()) @ U.T
        for sv in solvers:
            v = (((sample(den, y0.clone(), sc, sv, mu, lam, U) - mu) @ U).var(0) / lam)
            print(f"  NFE {S:2d} {sv:5s}: min {v.min():.3f} max {v.max():.3f}  ", v.numpy().round(3))

    m = torch.tensor([[-2.0, 0.0], [2.0, 0.0]]); v0 = 0.1

    def den2(y, s):
        lw = -((y[:, None, :] - m[None]) ** 2).sum(-1) / (2 * (v0 + s ** 2)); r = torch.softmax(lw, 1)
        return (r[..., None] * (m[None] + (v0 / (v0 + s ** 2)) * (y[:, None, :] - m[None]))).sum(1)

    X = torch.cat([m[0] + v0 ** .5 * torch.randn(100000, 2), m[1] + v0 ** .5 * torch.randn(100000, 2)])
    mu2 = X.mean(0); lam2, U2 = torch.linalg.eigh(torch.cov(X.T))

    def stats(y): return ((y[:, 0].abs() - 2) ** 2).mean().item(), y[:, 1].var().item(), (y[:, 0] > 0).double().mean().item()
    print("(b) two-mode mixture: within-mode var (bimodal axis), var (Gaussian axis), fraction in the right mode")
    print("  data            : %.4f %.4f %.3f" % stats(X))
    for S in [5, 10, 200]:
        sc = quad_s(S) if S < 200 else [float(s) for s in torch.logspace(math.log10(25.736), -2, S)]
        y0 = mu2 + (torch.randn(100000, 2) * (lam2 + sc[0] ** 2).sqrt()) @ U2.T
        for sv in (solvers if S < 200 else ["ddim"]):
            print(f"  NFE {S:3d} {sv:5s} : %.4f %.4f %.3f" % stats(sample(den2, y0.clone(), sc, sv, mu2, lam2, U2)))


if __name__ == "__main__":
    main()
