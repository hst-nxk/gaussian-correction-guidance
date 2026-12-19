"""scripts/local_gain.py: the local errors e (base solver on the network) and d (base solver on the Gaussian part) from
the state and history on the reference flow."""
import os
import sys

import pytest
import torch

from gcgg import schedules, solvers
from helpers import random_gaussian, random_mixture, moment_model

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import local_gain  # noqa: E402


def _grid(N):
    return schedules.make("edm", N, {"s_min": 0.002, "s_max": 80.0}, end="zero")


@pytest.mark.parametrize("order", [1, 2, 3])
def test_gaussian_local_error_is_the_correction(order):
    """On Gaussian data the network is D_G, so e = d: GC removes the local error exactly (Prop. A.1(i))."""
    G, mean, _ = random_gaussian(d=8, seed=2)
    c = mean.to(torch.float64).expand(5, 8)
    y0 = c + 80.0 * torch.randn(5, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    steps = local_gain.local_errors(lambda y, s: G.denoise(y, s, c), y0, _grid(8), G, c, order, sub=64)
    assert len(steps) == 7
    for s, e, d, _ in steps:
        assert float((e - d).norm() / e.norm()) < 1e-3          # error of the reference solve


def test_reference_matches_exact_gaussian_flow():
    G, mean, _ = random_gaussian(d=6, seed=5)
    c = mean.to(torch.float64).expand(3, 6)
    y0 = c + 80.0 * torch.randn(3, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    nodes = [s for s in _grid(6) if s > 0]
    ys, _ = local_gain.fine_reference(lambda y, s: G.denoise(y, s, c), y0, nodes, 256)
    for s, y in zip(nodes, ys):
        ex = G.flow(y0, nodes[0], s, c)
        assert float((y - ex).norm() / ex.norm()) < 2e-6           # order 2 in the substeps


def test_gc_local_error_on_mixture():
    """e - d is the local error of one GC step taken from the reference state and history, and the gains sum to
    E|e|^2 - E|e - d|^2."""
    gmm = random_mixture(d=4, seed=3)
    G, _ = moment_model(gmm)
    c = G.mean.to(torch.float64).expand(6, 4)
    y0 = c + 80.0 * torch.randn(6, 4, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    sig = _grid(6)
    steps = local_gain.local_errors(gmm.denoise, y0, sig, G, c, 2, sub=64)
    # GC on DDIM from the reference state (no history needed) must give the same e - d as order 1 here
    nodes = [s for s in sig if s > 0]
    ys, _ = local_gain.fine_reference(gmm.denoise, y0, nodes, 64)
    st1 = local_gain.local_errors(gmm.denoise, y0, sig, G, c, 1, sub=64)
    for k, (s, e, d, _) in enumerate(st1):
        one = solvers.run("ddim", gmm.denoise, ys[k], [nodes[k], nodes[k + 1]], gc=solvers.GC(G, c))
        assert torch.allclose(ys[k + 1] - one, e - d, rtol=1e-9, atol=1e-9)
    acc = local_gain.Accumulator(G, 2, [0.25, 1.0])
    acc.add(steps, 6)
    rows, total = acc.result()
    for r in rows:
        assert sum(r["gain"]) == pytest.approx(sum(r["base"]) - sum(r["gc"]), rel=1e-9, abs=1e-15)
        assert r["cum_gain"][-1] == pytest.approx(sum(r["gain"]), rel=1e-9, abs=1e-15)


def test_reference_error_estimate():
    """The sub/2 check estimates the reference error at each node within a factor of two (order 2)."""
    G, mean, _ = random_gaussian(d=6, seed=5)
    c = mean.to(torch.float64).expand(3, 6)
    y0 = c + 80.0 * torch.randn(3, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    sig = _grid(6)
    nodes = [s for s in sig if s > 0]
    ys, _ = local_gain.fine_reference(lambda y, s: G.denoise(y, s, c), y0, nodes, 64)
    steps = local_gain.local_errors(lambda y, s: G.denoise(y, s, c), y0, sig, G, c, 2, sub=64, check=True)
    for k, (s, e, d, r) in enumerate(steps):
        true = G.flow(y0, nodes[0], nodes[k + 1], c) - ys[k + 1]
        assert 0.5 < float((-r).norm() / true.norm()) < 2.0


def test_run_batches_on_toy_model():
    """The batch loop of the script on the class-conditional toy model of test_pipeline (Gaussian with class centers)."""
    from gcgg import gaussian
    from gcgg.sampling import Method
    from test_pipeline import ToyImageModel, _stats
    model = ToyImageModel()
    G = gaussian.build(_stats(model), kind="full", cond=True, basis_dtype=torch.float64)
    acc = local_gain.Accumulator(G, 4, [0.1, 1.0])
    local_gain.run_batches(model, Method(solver="dpmpp2m", nfe=6), G, None, "balanced", None, None, list(range(6)), 4,
                           acc, 16, True)
    rows, total = acc.result()
    from gcgg.sampling import build_grid
    sig = build_grid(model, Method(solver="dpmpp2m", nfe=6))
    assert acc.n == 6 and len(rows) == sum(1 for s in sig[1:] if s > 0)
    for r in rows:
        assert all(b >= 0 for b in r["base"]) and r["ref"] is not None
        assert sum(r["gain"]) == pytest.approx(sum(r["base"]) - sum(r["gc"]), rel=1e-9, abs=1e-15)
