"""Equivalence with reference implementations: the paper's CIFAR-10 code (cifar_gg.integrate_gc), the official AREX
samplers (arex_cifar10.sample, arex_sit.sample_cfsc), and diffusers' EDM DPM-Solver++ scheduler."""
import math

import numpy as np
import pytest
import torch

from gcgg import arex, gaussian, schedules, solvers
from gcgg.guidance import Guided, Term
from gcgg.models.base import DiffusionModel
from helpers import moment_model, random_mixture


# ------------------------------------------------------------------ the paper's CIFAR-10 code (copied logic)

def wt(segs, t):
    for lo, hi, w in segs:
        if lo <= t <= hi:
            return w
    return 0.0


def ref_integrate_gc(eps_fn, B, segs, x, seq, nxt, abar, lam, U, muf, order):
    """cifar_gg.integrate_gc without autocast; G.fwd / G.inv = full basis."""
    k = len(x)
    prevD = lp = s0 = None
    y = x / math.sqrt(float(abar[seq[-1]]))
    for i, j in zip(reversed(seq), reversed(nxt)):
        a_ = float(abar[i])
        an = float(abar[j]) if j >= 0 else 1.0
        s1 = math.sqrt((1 - a_) / a_)
        xin = math.sqrt(a_) * y
        eps = eps_fn(xin, i)
        D = y - s1 * eps
        w = wt(segs, 1 / (1 + s1))
        lb = -math.log(s1)
        if w != 0:
            D = D + w * (D - B(xin, a_))
        if j < 0:
            y = D
        else:
            s2 = math.sqrt((1 - an) / an)
            h = -math.log(s2) - lb
            ra = s2 / s1
            phi = ((lam + s2 ** 2) / (lam + s1 ** 2)).sqrt()
            if prevD is None or order == 1:
                Dc = D
                g = lam / (lam + s1 ** 2)
            else:
                r = (lb - lp) / h
                c1, c0 = 1 + 1 / (2 * r), 1 / (2 * r)
                Dc = c1 * D - c0 * prevD
                g = c1 * lam / (lam + s1 ** 2) - c0 * lam / ((lam + s0 ** 2) * (lam + s1 ** 2)).sqrt()
            z = (y - muf) @ U
            y = ra * y + (1 - ra) * Dc + (z * (phi - ra - (1 - ra) * g)) @ U.T
            prevD, lp, s0 = D, lb, s1
    return y


class _EpsAsModel(DiffusionModel):
    def __init__(self, gmm):
        super().__init__("cpu")
        self.gmm, self.shape = gmm, gmm.shape

    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        return self.gmm.denoise(y, s)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("segs", [[], [(0.1, 0.7, 0.25)]])
@pytest.mark.parametrize("S", [5, 10])
def test_matches_cifar_gg_integrate_gc(order, segs, S):
    gmm = random_mixture(d=6, seed=3, sep=2.0)
    G, mu = moment_model(gmm)
    abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
    seq = sorted(set(int(v) for v in (torch.linspace(0, math.sqrt(800), S, dtype=torch.float64) ** 2)))
    nxt = [-1] + seq[:-1]
    s_of = lambda i: math.sqrt((1 - float(abar[i])) / float(abar[i]))
    eps_fn = lambda xin, i: (xin / math.sqrt(float(abar[i])) - gmm.denoise(xin / math.sqrt(float(abar[i])), s_of(i))) / s_of(i)
    B = lambda xin, a: G.denoise(xin / math.sqrt(a), math.sqrt((1 - a) / a), mu.expand(len(xin), 6))
    x = torch.randn(16, 6, generator=torch.Generator().manual_seed(0))
    ref = ref_integrate_gc(eps_fn, B, segs, x, seq, nxt, abar, G.lam, G.U, mu, order)
    # the package: quad grid, VP prior, DPM-Solver++(1/2M) + GC, GG on the same interval
    sig = schedules.quad(S, abar)
    c = mu.expand(16, 6)
    terms = [Term("gg", w, lo, hi) for lo, hi, w in segs]
    den = Guided(_EpsAsModel(gmm), None, terms, G, c)
    y0 = math.sqrt(1 + sig[0] ** 2) * x
    out = solvers.dpmpp(den, y0, sig, gc=solvers.GC(G, c), order=order)
    assert torch.allclose(out, ref, rtol=1e-9, atol=1e-9), float((out - ref).abs().max())


# ------------------------------------------------------------------ official AREX (copied logic, float64)

class OfficialAREX:
    def __init__(self, lam, U, m1, UG=None, PHI=None):
        self.lam, self.U, self.m1e, self.UG, self.PHI = lam, U, m1 @ U, UG, PHI

    def sig(self, t):
        return torch.sqrt((1 - t) ** 2 + t ** 2 * self.lam)

    def k(self, t):
        return (-(1 - t) + t * self.lam) / self.sig(t) ** 2

    def v_G(self, t, xe, me=None):
        me = self.m1e if me is None else me
        return me + self.k(t) * (xe - t * me)

    def prop(self, s, t, xe, me=None):
        me = self.m1e if me is None else me
        return t * me + (self.sig(t) / self.sig(s)) * (xe - s * me)

    def phi_at(self, u):
        i = torch.searchsorted(self.UG, u.clamp(self.UG[0], self.UG[-1]), right=True).clamp(1, len(self.UG) - 1)
        lo, hi = self.UG[i - 1], self.UG[i]
        f = ((u - lo) / (hi - lo).clamp_min(1e-12)).unsqueeze(-1)
        return self.PHI[i - 1] * (1 - f) + self.PHI[i] * f

    def wker(self, s, t, wfun=None, uref=None, nq=160):
        u = torch.linspace(s, t, nq, dtype=torch.float64)[:, None]
        l = self.lam[None, :]
        w = torch.sqrt((1 - t) ** 2 + t ** 2 * l) / torch.sqrt((1 - u) ** 2 + u ** 2 * l)
        if self.PHI is not None and uref is not None:
            w = w * (self.phi_at(u.squeeze(1)) / self.phi_at(torch.tensor([uref], dtype=torch.float64)).clamp_min(1e-20))
        if wfun is not None:
            w = w * wfun(u)
        return torch.trapezoid(w, u.squeeze(1), dim=0)

    def sample(self, v_theta, x0, scheme, rho, nfe, tmin):            # arex_cifar10.sample
        ts = np.linspace(tmin, 1.0, nfe + 1)
        us = [ts[i] + rho * (ts[i + 1] - ts[i]) for i in range(nfe)]
        W0 = [self.wker(ts[i], ts[i + 1], uref=us[i]) for i in range(nfe)]
        W1 = [self.wker(ts[i], ts[i + 1], lambda u, c=us[i]: u - c, uref=us[i]) for i in range(nfe)]
        W2 = [self.wker(ts[i], ts[i + 1], lambda u, c=us[i], c1=us[i - 1]: (u - c) * (u - c1), uref=us[i])
              if i >= 2 else None for i in range(nfe)]
        xe = x0 @ self.U
        hist = []
        for i in range(nfe):
            xu = self.prop(ts[i], us[i], xe)
            r = v_theta(us[i], xu @ self.U.T) @ self.U - self.v_G(us[i], xu)
            step = self.prop(ts[i], ts[i + 1], xe) + W0[i] * r
            if scheme in ("ab2", "ab3") and hist:
                u1, r1 = hist[-1]
                f01 = (r - r1) / (us[i] - u1)
                step = step + W1[i] * f01
                if scheme == "ab3" and len(hist) >= 2 and W2[i] is not None:
                    u2, r2 = hist[-2]
                    step = step + W2[i] * ((f01 - (r1 - r2) / (u1 - u2)) / (us[i] - u2))
            xe = step
            hist.append((us[i], r))
            hist = hist[-2:]
        return xe @ self.U.T

    def sample_cfsc(self, v_w, x0, scheme, rho, nfe, tmin, m1, alpha):  # arex_sit.sample_cfsc
        ts = np.linspace(tmin, 1.0, nfe + 1)
        xe = x0 @ self.U
        me = None
        hist = []
        for i in range(nfe):
            s, t = float(ts[i]), float(ts[i + 1])
            u = s if i == 0 else s + rho * (t - s)
            xu = xe if i == 0 else self.prop(s, u, xe, me)
            vv = v_w(u, xu @ self.U.T)
            if me is None:
                me = (m1 + alpha * ((xu @ self.U.T + (1 - u) * vv) - m1)) @ self.U
            r = (vv @ self.U) - self.v_G(u, xu, me)
            step = self.prop(s, t, xe, me) + self.wker(s, t, uref=u) * r
            if scheme in ("ab2", "ab3") and hist:
                u1, r1 = hist[-1]
                f01 = (r - r1) / (u - u1)
                step = step + self.wker(s, t, lambda q, c=u: q - c, uref=u) * f01
                if scheme == "ab3" and len(hist) >= 2:
                    u2, r2 = hist[-2]
                    f012 = (f01 - (r1 - r2) / (u1 - u2)) / (u - u2)
                    step = step + self.wker(s, t, lambda q, c=u, c1=u1: (q - c) * (q - c1), uref=u) * f012
            xe = step
            hist.append((u, r))
            hist = hist[-2:]
        return xe @ self.U.T


def _arex_setup(with_profile):
    gmm = random_mixture(d=5, seed=7, sep=1.5)
    G, mu = moment_model(gmm)
    UG = PHI = None
    prof = None
    if with_profile:
        UG = torch.linspace(1e-3, 1.0, 51, dtype=torch.float64)[:-1]
        PHI = 0.5 + torch.rand(50, 5, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        prof = {"u": UG, "phi": PHI}
    off = OfficialAREX(G.lam, G.U, mu, UG, PHI)
    v_theta = lambda t, x: (gmm.denoise(x / t, (1 - t) / t) - x) / (1 - t)
    return gmm, G, mu, off, v_theta, prof


@pytest.mark.parametrize("scheme", ["one", "ab2", "ab3"])
@pytest.mark.parametrize("with_profile", [False, True])
@pytest.mark.parametrize("nfe", [2, 4, 7])
def test_matches_official_arex(scheme, with_profile, nfe):
    gmm, G, mu, off, v_theta, prof = _arex_setup(with_profile)
    tmin = 1e-3
    x0 = torch.randn(8, 5, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    ref = off.sample(v_theta, x0, scheme, 0.2, nfe, tmin)
    sig = schedules.uniform_t(nfe, tmin)
    out = arex.sample(lambda y, s: gmm.denoise(y, s), x0 / tmin, sig, arex.Surrogate(G, prof), scheme, 0.2,
                      center=mu.expand(8, 5), center_mode="fixed")
    assert torch.allclose(out, ref, rtol=1e-8, atol=1e-8), float((out - ref).abs().max())


@pytest.mark.parametrize("scheme", ["one", "ab2", "ab3"])
@pytest.mark.parametrize("with_profile", [False, True])
def test_matches_official_arex_c(scheme, with_profile):
    gmm, G, mu, off, v_theta, prof = _arex_setup(with_profile)
    tmin, nfe, alpha = 1e-3, 5, 0.37
    x0 = torch.randn(8, 5, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    ref = off.sample_cfsc(v_theta, x0, scheme, 0.1, nfe, tmin, mu, alpha)
    out = arex.sample(lambda y, s: gmm.denoise(y, s), x0 / tmin, schedules.uniform_t(nfe, tmin), arex.Surrogate(G, prof),
                      scheme, 0.1, center_mode="alpha", m1=mu, alpha=alpha)
    assert torch.allclose(out, ref, rtol=1e-8, atol=1e-8), float((out - ref).abs().max())


@pytest.mark.parametrize("scheme", ["one", "ab2", "ab3"])
def test_arex_with_a_singular_covariance(scheme):
    """Eigenvalues of zero (fewer samples than dimensions) are raised to 1e-8 as in the official moments (arex/cfm.py,
    scripts/sana/sana_moments.py); at zero the weights of the last step would be 0 / 0."""
    gmm, G, mu, off, v_theta, prof = _arex_setup(True)
    lam = torch.where(G.lam > G.lam.sort().values[1], G.lam, 0.0)
    G = gaussian.Full(mu, lam, G.U, (5,), basis_dtype=torch.float64)
    off.lam = lam.clamp_min(1e-8)
    x0 = torch.randn(8, 5, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    ref = off.sample_cfsc(v_theta, x0, scheme, 0.35, 4, 1e-3, mu, 0.3)
    out = arex.sample(gmm.denoise, x0 / 1e-3, schedules.uniform_t(4, 1e-3), arex.Surrogate(G, prof), scheme, 0.35,
                      center_mode="alpha", m1=mu, alpha=0.3)
    assert int((lam == 0).sum()) == 2 and torch.isfinite(out).all()
    assert torch.allclose(out, ref, rtol=1e-8, atol=1e-8), float((out - ref).abs().max())


def test_arex_exact_on_gaussian():
    from helpers import random_gaussian
    G, mean, cov = random_gaussian(d=6, seed=8)
    c = mean.expand(4, 6)
    sig = schedules.uniform_t(3, 1e-3)
    y0 = c + sig[0] * torch.randn(4, 6, generator=torch.Generator().manual_seed(0))
    for scheme in ("one", "ab2", "ab3"):
        out = arex.sample(lambda y, s: G.denoise(y, s, c), y0, sig, arex.Surrogate(G), scheme, 0.3, center=c)
        assert torch.allclose(out, G.flow(y0, sig[0], 0.0, c), rtol=1e-9, atol=1e-9)


# ------------------------------------------------------------------ diffusers' EDM DPM-Solver++ (2M / 3M)

@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("N", [4, 5, 8, 12])     # diffusers lowers the final orders only below 15 steps
def test_dpmpp_matches_diffusers(order, N):
    diffusers = pytest.importorskip("diffusers")
    gmm = random_mixture(d=4, seed=9)
    sig = schedules.edm(N, 0.002, 80.0)
    sched = diffusers.EDMDPMSolverMultistepScheduler(sigma_min=0.002, sigma_max=80.0, sigma_data=0.5, rho=7.0,
                                                     solver_order=order, algorithm_type="dpmsolver++",
                                                     final_sigmas_type="zero", lower_order_final=True,
                                                     euler_at_final=False, prediction_type="epsilon")
    sched.set_timesteps(N)
    sched.sigmas = torch.tensor(sig, dtype=torch.float64)
    y0 = 80.0 * torch.randn(6, 4, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    x = y0.clone()
    for i, t in enumerate(sched.timesteps):
        s = float(sched.sigmas[i])
        D = gmm.denoise(x, s)
        c_skip, c_out = 0.25 / (s * s + 0.25), s * 0.5 / math.sqrt(s * s + 0.25)
        x = sched.step((D - c_skip * x) / c_out, t, x).prev_sample
    out = solvers.dpmpp(gmm.denoise, y0, sig, order=order)
    assert torch.allclose(out, x, rtol=1e-8, atol=1e-8), float((out - x).abs().max())
