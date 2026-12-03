"""Prop. 4.2(i): with the Wiener denoiser every solver with GC lands on the exact Gaussian flow (float64), for every
covariance model; without GC the solvers are not exact."""
import math

import pytest
import torch

from gcgg import gaussian, schedules, solvers
from helpers import random_gaussian

CONFIGS = [("ddim", {}), ("dpmpp2m", {}), ("dpmpp3m", {}),
           ("unipc", {"order": 1, "variant": "bh2"}), ("unipc", {"order": 2, "variant": "bh1"}),
           ("unipc", {"order": 2, "variant": "bh2"}), ("unipc", {"order": 3, "variant": "bh1"}),
           ("unipc", {"order": 3, "variant": "bh2"}), ("deis", {"order": 1}), ("deis", {"order": 2}),
           ("deis", {"order": 3}), ("ipndm", {"order": 2}), ("ipndm", {"order": 4}), ("heun", {}),
           ("cab", {"order": 2}), ("cab", {"order": 3}), ("cab", {"order": 3, "gamma": 0.0}),
           ("cab", {"order": 2, "flow_start": True}), ("cab", {"order": 3, "flow_start": True}),
           ("heun", {"flow": True}), ("deis", {"order": 3, "time": "flow"}), ("deis", {"order": 2, "time": "flow"}),
           ("deis", {"order": 3, "time": "vp", "vp": schedules.vp_time(0.002, 80.0)})]


def _models():
    G, mean, cov = random_gaussian(d=12, seed=1, shape=(3, 2, 2))
    out = [("full", G)]
    out.append(("lowrank", gaussian.from_moments(mean, cov, (3, 2, 2), kind="lowrank", rank=4, basis_dtype=torch.float64)))
    out.append(("diag", gaussian.from_moments(mean, cov, (3, 2, 2), kind="diag", basis_dtype=torch.float64)))
    out.append(("iso", gaussian.from_moments(mean, cov, (3, 2, 2), kind="iso", basis_dtype=torch.float64)))
    g = torch.Generator().manual_seed(5)
    e = torch.rand(2, 2, 3, generator=g) * 2 + 1e-3
    V = torch.linalg.qr(torch.randn(2, 2, 3, 3, generator=g))[0]
    out.append(("dct", gaussian.DCT(mean, e, V, (3, 2, 2), basis_dtype=torch.float64)))
    return out


@pytest.mark.parametrize("kind,G", _models())
@pytest.mark.parametrize("name,opts", CONFIGS)
@pytest.mark.parametrize("N", [1, 2, 3, 5, 8])
def test_gc_lands_on_exact_flow(kind, G, name, opts, N):
    g = torch.Generator().manual_seed(2)
    c = G.mean.to(torch.float64).expand(4, G.d)
    sig = schedules.edm(N, 0.002, 80.0)
    y0 = c + 80.0 * torch.randn(4, G.d, generator=g)
    den = lambda y, s: G.denoise(y, s, c)
    exact = G.flow(y0, sig[0], 0.0, c)
    out = solvers.run(name, den, y0, sig, gc=solvers.GC(G, c, final=True), **opts)
    err = float((out - exact).abs().max() / exact.abs().max())
    assert err < 1e-10, (kind, name, opts, N, err)


@pytest.mark.parametrize("spec", ["edm", "logsnr"])
@pytest.mark.parametrize("name,opts", [c for c in CONFIGS if c[0] != "cab"])
@pytest.mark.parametrize("N", [1, 2, 5])
def test_gc_exact_on_grids_ending_at_s_min(spec, name, opts, N):
    """Grids of EDM models (schedules.make(..., end='smin')): every corrected step, the last one included, lands on
    the exact flow to s_min."""
    G, mean, cov = random_gaussian(d=10, seed=4)
    c = mean.to(torch.float64).expand(4, 10)
    sig = schedules.make(spec, N, {"s_min": 0.002, "s_max": 80.0}, end="smin")
    assert len(sig) == N + 1 and abs(sig[-1] - 0.002) < 1e-15
    y0 = c + 80.0 * torch.randn(4, 10, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    exact = G.flow(y0, sig[0], sig[-1], c)
    out = solvers.run(name, lambda y, s: G.denoise(y, s, c), y0, sig, gc=solvers.GC(G, c), **opts)
    err = float((out - exact).abs().max() / exact.abs().max())
    assert err < 1e-10, (spec, name, opts, N, err)


@pytest.mark.parametrize("name,opts", [("ddim", {}), ("dpmpp2m", {}), ("unipc", {}), ("heun", {}), ("cab", {})])
def test_without_gc_not_exact(name, opts):
    G, mean, cov = random_gaussian(d=8, seed=3)
    c = mean.expand(4, 8)
    sig = schedules.edm(5, 0.002, 80.0)
    y0 = c + 80.0 * torch.randn(4, 8, generator=torch.Generator().manual_seed(0))
    out = solvers.run(name, lambda y, s: G.denoise(y, s, c), y0, sig, **opts)
    exact = G.flow(y0, sig[0], 0.0, c)
    assert float((out - exact).abs().max()) > 1e-4


def test_ddim_factor_closed_form():
    """The DDIM factor per eigendirection is prod_k (lam + s_k s_{k+1}) / (lam + s_k^2) (Prop. 3.3)."""
    lam = torch.tensor([1e-3, 0.1, 1.0, 10.0])
    G = gaussian.Diag(torch.zeros(4), lam, (4,), basis_dtype=torch.float64)
    sig = schedules.edm(6, 0.002, 80.0)
    zero = torch.zeros(1, 4)
    A = solvers.run("ddim", lambda y, s: G.denoise(y, s, zero), torch.ones(1, 4), sig)[0]
    m = torch.ones(4)
    for s1, s2 in zip(sig[:-1], sig[1:]):
        m = m * (lam + s1 * s2) / (lam + s1 ** 2)
    assert torch.allclose(A, m, rtol=1e-12, atol=0)


def test_ge_exact_on_gaussian():
    G, mean, cov = random_gaussian(d=8, seed=4)
    c = mean.expand(3, 8)
    sig = schedules.edm(4, 0.002, 80.0)
    y0 = c + 80.0 * torch.randn(3, 8, generator=torch.Generator().manual_seed(0))
    for name in ("ge", "ge2m"):
        out = solvers.run(name, lambda y, s: G.denoise(y, s, c), y0, sig, gauss=G, center=c)
        # GE is exact up to the final step y = D(y_{N-1}, s_{N-1}), which differs from the flow to 0
        y_last = G.flow(y0, sig[0], sig[-2], c)
        assert torch.allclose(out, G.denoise(y_last, sig[-2], c), rtol=1e-9, atol=1e-9)


def test_ddim_eta_gc_matches_marginal():
    """Stochastic DDIM with GC: on Gaussian data the samples have the data covariance."""
    G, mean, cov = random_gaussian(d=3, seed=6, lam_range=(0.05, 2.0))
    n = 40000
    g = torch.Generator().manual_seed(0)
    c = mean.expand(n, 3)
    sig = schedules.edm(6, 0.002, 80.0)
    y0 = G.sqrt_marginal(torch.randn(n, 3, generator=g), sig[0], c)
    noise = lambda k, j: torch.randn(n, 3, generator=g)
    for eta in (0.0, 0.5, 1.0):
        out = solvers.run("ddim_eta", lambda y, s: G.denoise(y, s, c), y0, sig, gc=solvers.GC(G, c, final=True), eta=eta, noise=noise)
        emp = torch.cov(out.T)
        assert torch.allclose(out.mean(0), mean, atol=0.03), eta
        assert float((emp - cov).abs().max() / cov.abs().max()) < 0.05, eta


def test_gc_without_final_returns_denoiser_output():
    """The paper's Algorithm 1: GC iterates lie on the flow down to s_K and the output is D(y_K, s_K)."""
    G, mean, cov = random_gaussian(d=8, seed=9)
    c = mean.expand(4, 8)
    sig = schedules.edm(5, 0.002, 80.0)
    y0 = c + 80.0 * torch.randn(4, 8, generator=torch.Generator().manual_seed(0))
    for name in ("ddim", "dpmpp2m", "unipc", "heun"):
        out = solvers.run(name, lambda y, s: G.denoise(y, s, c), y0, sig, gc=solvers.GC(G, c))
        yK = G.flow(y0, sig[0], sig[-2], c)
        assert torch.allclose(out, G.denoise(yK, sig[-2], c), rtol=1e-10, atol=1e-10), name
