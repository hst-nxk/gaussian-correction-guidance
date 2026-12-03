"""Empirical convergence orders on a 2-component Gaussian mixture with its exact denoiser (catches wrong solver
coefficients).  The grids end at s_min > 0 and the error is measured there (the step to s = 0 is first order by
design).  Reference: DPM-Solver++(3M) with 6000 log-uniform steps (accuracy ~2e-7).  GC keeps the order (Prop. A.1).
The first-order warm-up step limits the global order of 3M and DEIS-3 to 2 (their third order assumes exact starting
values); UniPC's corrected warm-up keeps order 3."""
import functools
import math

import numpy as np
import pytest
import torch

from gcgg import solvers
from helpers import moment_model, random_mixture

S_MIN, S_MAX = 0.01, 20.0


def grid(N):
    return list(np.exp(np.linspace(math.log(S_MAX), math.log(S_MIN), N + 1)))


@functools.lru_cache(maxsize=1)
def problem():
    gmm = random_mixture(d=3, seed=0)
    G, mu = moment_model(gmm)
    g = torch.Generator().manual_seed(0)
    y0 = gmm.sample_data(64, generator=g) + S_MAX * torch.randn(64, gmm.d, generator=g)
    ref = solvers.dpmpp(gmm.denoise, y0, grid(6000), order=3)
    return gmm, G, mu.expand(64, gmm.d), y0, ref


@pytest.mark.parametrize("name,opts,p,Ns", [
    ("ddim", {}, 1, (40, 80, 160)), ("dpmpp2m", {}, 2, (80, 160, 320)), ("dpmpp3m", {}, 2, (40, 80, 160)),
    ("unipc", {"order": 2, "variant": "bh2"}, 3, (40, 80, 160)), ("unipc", {"order": 3, "variant": "bh2"}, 3, (20, 40, 80)),
    ("unipc", {"order": 3, "variant": "bh1"}, 3, (20, 40, 80)), ("deis", {"order": 2}, 2, (80, 160, 320)),
    ("deis", {"order": 3}, 2, (80, 160, 320)), ("heun", {}, 2, (40, 80, 160)), ("cab", {"order": 2}, 2, (80, 160, 320)),
    ("cab", {"order": 3}, 2, (80, 160, 320))])
@pytest.mark.parametrize("gc", [False, True])
def test_order(name, opts, p, Ns, gc):
    gmm, G, c, y0, ref = problem()
    e = []
    for N in Ns:
        out = solvers.run(name, gmm.denoise, y0, grid(N), gc=solvers.GC(G, c) if gc else None, **opts)
        e.append(float(((out - ref) ** 2).sum(1).mean().sqrt()))
    slope = math.log(e[-2] / e[-1]) / math.log(Ns[-1] / Ns[-2])
    assert slope > p - 0.35, (name, opts, gc, e, slope)
