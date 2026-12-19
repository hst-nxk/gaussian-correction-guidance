"""Ablation options of GC (solvers.GC): the directions of GC-R (top / bottom / random) and the history of the Gaussian
solver (surrogate = the method / actual).  The defaults reproduce the method; the ablations stay exact on Gaussian
data where they should, and differ from the method on non-Gaussian data."""
import pytest
import torch

from gcgg import schedules, solvers
from helpers import random_gaussian, random_mixture, moment_model

ANCHORED = [("ddim", {}), ("dpmpp2m", {}), ("dpmpp3m", {}), ("deis", {"order": 3}), ("ipndm", {"order": 4})]


def _setup(d=10, n=4, seed=4):
    G, mean, cov = random_gaussian(d=d, seed=seed)
    c = mean.to(torch.float64).expand(n, d)
    y0 = c + 80.0 * torch.randn(n, d, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    return G, c, y0


@pytest.mark.parametrize("name,opts", ANCHORED)
@pytest.mark.parametrize("N", [1, 2, 5, 8])
def test_actual_history_exact_on_gaussian(name, opts, N):
    """With D = D_G every GC iterate lies on the exact flow, so the actual history is the surrogate history."""
    G, c, y0 = _setup()
    sig = schedules.make("edm", N, {"s_min": 0.002, "s_max": 80.0}, end="smin")
    exact = G.flow(y0, sig[0], sig[-1], c)
    out = solvers.run(name, lambda y, s: G.denoise(y, s, c), y0, sig, gc=solvers.GC(G, c, history="actual"), **opts)
    assert float((out - exact).abs().max() / exact.abs().max()) < 1e-10


def test_actual_history_equals_surrogate_for_ddim_on_mixture():
    """DDIM has no history: both variants coincide on any denoiser."""
    gmm = random_mixture(d=4, seed=3)
    G, _ = moment_model(gmm)
    c = G.mean.to(torch.float64).expand(6, 4)
    y0 = c + 80.0 * torch.randn(6, 4, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    sig = schedules.make("edm", 6, {"s_min": 0.002, "s_max": 80.0}, end="smin")
    a = solvers.run("ddim", gmm.denoise, y0, sig, gc=solvers.GC(G, c))
    b = solvers.run("ddim", gmm.denoise, y0, sig, gc=solvers.GC(G, c, history="actual"))
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", ["dpmpp2m", "dpmpp3m", "ipndm"])
def test_actual_history_differs_on_mixture(name):
    gmm = random_mixture(d=4, seed=3)
    G, _ = moment_model(gmm)
    c = G.mean.to(torch.float64).expand(6, 4)
    y0 = c + 80.0 * torch.randn(6, 4, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    sig = schedules.make("edm", 6, {"s_min": 0.002, "s_max": 80.0}, end="smin")
    a = solvers.run(name, gmm.denoise, y0, sig, gc=solvers.GC(G, c))
    b = solvers.run(name, gmm.denoise, y0, sig, gc=solvers.GC(G, c, history="actual"))
    assert float((a - b).abs().max()) > 1e-8


@pytest.mark.parametrize("name,opts", [("heun", {}), ("unipc", {"order": 3})])
def test_actual_history_rejects_unanchored_stages(name, opts):
    G, c, y0 = _setup()
    sig = schedules.make("edm", 4, {"s_min": 0.002, "s_max": 80.0}, end="smin")
    with pytest.raises(ValueError):
        solvers.run(name, lambda y, s: G.denoise(y, s, c), y0, sig, gc=solvers.GC(G, c, history="actual"), **opts)


def test_dirs_top_is_the_default_and_full_rank_ignores_dirs():
    G, c, y0 = _setup()
    sig = schedules.make("logsnr", 5, {"s_min": 0.002, "s_max": 80.0}, end="smin")
    den = lambda y, s: G.denoise(y, s, c) + 0.05 * torch.sin(y)      # a non-Gaussian remainder
    ref = solvers.run("dpmpp2m", den, y0, sig, gc=solvers.GC(G, c, rank=3))
    top = solvers.run("dpmpp2m", den, y0, sig, gc=solvers.GC(G, c, rank=3, dirs="top"))
    assert torch.equal(ref, top)
    full = solvers.run("dpmpp2m", den, y0, sig, gc=solvers.GC(G, c))
    for dirs in ("bottom", "random"):
        out = solvers.run("dpmpp2m", den, y0, sig, gc=solvers.GC(G, c, rank=G.d, dirs=dirs))
        assert torch.allclose(out, full, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dirs", ["top", "bottom", "random"])
def test_dirs_exact_on_kept_directions_only(dirs):
    """With D = D_G, GC-R is exact along the corrected directions and equals the base solver along the others."""
    G, c, y0 = _setup()
    k = 4
    sig = schedules.make("logsnr", 5, {"s_min": 0.002, "s_max": 80.0}, end="smin")
    den = lambda y, s: G.denoise(y, s, c)
    gc = solvers.GC(G, c, rank=k, dirs=dirs, dirs_seed=7)
    out = solvers.run("dpmpp2m", den, y0, sig, gc=gc)
    base = solvers.run("dpmpp2m", den, y0, sig)
    exact = G.flow(y0, sig[0], sig[-1], c)
    z, zb, ze = (G.fwd(v - c) for v in (out, base, exact))
    keep = gc.keep if gc.keep is not None else torch.arange(G.d) < k
    assert int(keep.sum()) == k
    assert float((z[:, keep] - ze[:, keep]).abs().max()) < 1e-8 * float(ze.abs().max())
    assert torch.allclose(z[:, ~keep], zb[:, ~keep], rtol=1e-10, atol=1e-10)
    if dirs == "bottom":
        assert bool(keep[-k:].all())


def test_random_dirs_depend_on_seed():
    G, c, _ = _setup()
    a = solvers.GC(G, c, rank=4, dirs="random", dirs_seed=0).keep
    b = solvers.GC(G, c, rank=4, dirs="random", dirs_seed=1).keep
    assert not torch.equal(a, b)
