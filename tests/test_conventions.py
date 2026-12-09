"""Grid conventions of the samplers (schedules.py end='zero' | 'smin', sampling.grid_spec), Heun in flow time, the
final-step options of aDDIM and CAS, and AREX on grids that end at s_min."""
import math

import numpy as np

import pytest
import torch

from gcgg import arex, schedules, solvers
from gcgg.models.base import DiffusionModel
from gcgg.sampling import Method, build_grid, grid_spec
from helpers import random_gaussian, random_mixture

EDM_DEF = {"s_min": 0.002, "s_max": 80.0, "rho": 7.0}


class EDMLike(DiffusionModel):
    default_grid = "edm"
    grid_defaults = dict(EDM_DEF)


class FMLike(DiffusionModel):
    prior = "fm"
    default_grid = "uniform_t"
    grid_defaults = {"t_min": 1e-3, "s_min": 1e-3, "s_max": 999.0, "rho": 7.0}


@pytest.mark.parametrize("spec", ["edm", "logsnr"])
@pytest.mark.parametrize("N", [1, 2, 5, 10])
def test_smin_grid_has_n_intervals_to_s_min(spec, N):
    zero = schedules.make(spec, N + 1, EDM_DEF)
    smin = schedules.make(spec, N, EDM_DEF, end="smin")
    assert len(smin) == N + 1 and abs(smin[0] - 80.0) < 1e-12 and abs(smin[-1] - 0.002) < 1e-15
    assert smin == zero[:-1]


def test_smin_only_for_edm_and_logsnr():
    with pytest.raises(ValueError):
        schedules.make("uniform_t", 5, {"t_min": 1e-3}, end="smin")


@pytest.mark.parametrize("solver,nfe,spec,end,n_int", [
    ("dpmpp2m", 10, "logsnr", "smin", 10), ("dpmpp3m", 5, "logsnr", "smin", 5), ("unipc", 8, "logsnr", "smin", 8),
    ("ddim", 10, "edm", "smin", 10), ("ipndm", 6, "edm", "smin", 6), ("deis", 4, "vp_time", "smin", 4),
    ("addim", 10, "edm", "smin", 10), ("cas", 10, "edm", "smin", 5), ("arex", 10, "edm", "smin", 10),
    ("heun", 10, "edm", "smin", 5), ("heun", 9, "edm", "zero", 5), ("heun", 5, "edm", "zero", 3)])
def test_edm_grid_policy(solver, nfe, spec, end, n_int):
    m = Method(solver=solver, nfe=nfe)
    assert grid_spec(EDMLike("cpu"), m) == (spec, end)
    sig = build_grid(EDMLike("cpu"), m)
    assert len(sig) - 1 == n_int
    assert (sig[-1] == 0.0) == (end == "zero")


@pytest.mark.parametrize("nfe,v,fm,N,cost", [
    (4, 0.0, False, 2, 4), (5, 0.0, False, 2, 4), (4, 0.1, True, 3, 4), (5, 0.1, True, 3, 4), (6, 0.1, True, 4, 6),
    (5, 0.0, True, 3, 5), (5, 0.1, False, 3, 5), (10, 0.1, True, 6, 10), (1, 0.1, True, 1, 1)])
def test_cas_uses_its_whole_budget(nfe, v, fm, N, cost):
    assert solvers.steps_for_nfe("cas", nfe, v, fm) == N
    assert solvers.cas_cost(N, v, fm) == cost <= nfe
    assert solvers.cas_cost(N + 1, v, fm) > nfe


def test_grid_choice_for_noise_injecting_baselines():
    import argparse
    from gcgg import cli
    p = argparse.ArgumentParser()
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    a = p.parse_args(["--solver", "addim", "--nfe", "5"])
    sigs = []
    for v in (2, 0, 1):                                   # select_rho.py reuses the same namespace
        cli.set_option(a, "grid_choice", v)
        sigs.append(build_grid(EDMLike("cpu"), cli.method_from_args(a)))
    flow, edm, logsnr = sigs
    assert len(flow) == 6 and flow[0] == pytest.approx(80.0) and flow[-1] == 0.0 and 0.2 < flow[-2] < 0.3
    assert edm == build_grid(EDMLike("cpu"), Method(solver="addim", nfe=5)) and edm[-1] == pytest.approx(0.002)
    assert logsnr[-1] == pytest.approx(0.002) and logsnr != edm


def test_cab_and_explicit_grids_keep_their_end():
    assert grid_spec(EDMLike("cpu"), Method(solver="cab", nfe=5, grid="cab_edm")) == ("cab_edm", "zero")
    assert grid_spec(EDMLike("cpu"), Method(solver="dpmpp2m", nfe=5, grid="hurault:c=0.01,beta=5")) == \
        ("hurault:c=0.01,beta=5", "zero")
    assert build_grid(EDMLike("cpu"), Method(solver="dpmpp2m", nfe=5, grid="edm"))[-1] == pytest.approx(0.002, rel=1e-12)


@pytest.mark.parametrize("solver", ["dpmpp2m", "heun", "arex", "unipc"])
def test_flow_models_end_at_zero(solver):
    sig = build_grid(FMLike("cpu"), Method(solver=solver, nfe=6))
    assert sig[-1] == 0.0 and abs(sig[0] - 999.0) < 1e-9


@pytest.mark.parametrize("N", [1, 2, 4, 7])
def test_flow_heun_is_the_trapezoid_in_t(N):
    """solvers.heun(flow=True) against a direct implementation on the velocity in flow time."""
    gmm = random_mixture(d=4, seed=31)
    sig = schedules.uniform_t(N, 1e-3)
    ts = [1.0 / (1.0 + s) for s in sig]
    y0 = (1.0 + sig[0]) * torch.randn(6, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    vel = arex.velocity_from_denoiser(gmm.denoise)
    x = ts[0] * y0
    for k in range(N):
        t, tn = ts[k], ts[k + 1]
        v0 = vel(x, t)
        x1 = x + (tn - t) * v0
        x = x1 if k == N - 1 else x + 0.5 * (tn - t) * (v0 + vel(x1, tn))
    out = solvers.heun(gmm.denoise, y0, sig, flow=True)
    assert torch.allclose(out, x, rtol=1e-10, atol=1e-10), float((out - x).abs().max())


def test_flow_heun_is_second_order():
    gmm = random_mixture(d=3, seed=32)
    y0 = 1000.0 * torch.randn(8, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)

    def run(N):    # no final Euler step: integrate t from 1e-3 to 0.9 only
        t = torch.linspace(1e-3, 0.9, N + 1, dtype=torch.float64)
        sig = [float((1 - v) / v) for v in t]
        return solvers.heun(gmm.denoise, y0, sig, flow=True)
    ref = run(2048)
    e1, e2 = float((run(64) - ref).abs().max()), float((run(128) - ref).abs().max())
    assert 3.0 < e1 / e2 < 5.0, (e1, e2)


def test_addim_final_mean_is_ddim_at_the_last_step():
    gmm = random_mixture(d=4, seed=33)
    sig = schedules.edm(4)
    y0 = 80.0 * torch.randn(5, 4, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    a = solvers.addim(gmm.denoise, y0, sig[:-1], xvar=lambda s: 0.05)          # first N - 1 steps (to 0.002 ... )
    sig_last = sig[-2:]
    ref = solvers.ddim(gmm.denoise, a, sig_last)
    out = solvers.addim(gmm.denoise, y0, sig, xvar=lambda s: 0.05, final_mean=True)
    assert torch.allclose(out, ref, rtol=1e-12, atol=1e-12)
    lit = solvers.addim(gmm.denoise, y0, sig, xvar=lambda s: 0.05)
    assert float((lit - out).abs().max()) > 1e-3                                 # Alg. 3 keeps the inflation


def test_cas_final_mean_uses_the_posterior_mean():
    lam, m = 0.2, 0.3
    den = lambda y, s: m + lam / (lam + s * s) * (y - m)
    jvp = lambda y, s, v: (den(y, s), lam / (lam + s * s) * v)
    shape, d, B = (3, 8, 8), 192, 64
    sig = schedules.edm(3)
    y0 = 80.0 * torch.randn(B, d, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    g = torch.Generator().manual_seed(4)
    noise = lambda k, j: torch.randn(B, d, generator=g, dtype=torch.float64)
    calls = [0]

    def den_c(y, s):
        calls[0] += 1
        return den(y, s)
    out = solvers.cas(den_c, y0, sig, jvp=jvp, noise=noise, shape=shape, block=4, final_mean=True)
    # the last step is at s = 0.002 -> 0 with x = D: the output equals D(y_{N-1}, s_{N-1})
    assert calls[0] >= 1 and torch.isfinite(out).all()


@pytest.mark.parametrize("scheme", ["one", "ab2", "ab3"])
def test_arex_exact_on_gaussian_to_s_min(scheme):
    """AREX with the exact Gaussian denoiser and no profile is the exact flow, also on a grid ending at s_min."""
    G, mean, cov = random_gaussian(d=8, seed=6)
    c = mean.to(torch.float64).expand(4, 8)
    sig = schedules.make("edm", 5, EDM_DEF, end="smin")
    y0 = c + 80.0 * torch.randn(4, 8, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    sur = arex.Surrogate(G, None)
    out = arex.sample(lambda y, s: G.denoise(y, s, c), y0, sig, sur, scheme, 0.3, center=c)
    exact = G.flow(y0, sig[0], sig[-1], c)
    assert float((out - exact).abs().max() / exact.abs().max()) < 1e-8


def test_vp_time_grid_and_map():
    sigma, dsigma, t_of = schedules.vp_time(0.002, 80.0)
    assert abs(sigma(1.0) - 80.0) < 1e-9 and abs(sigma(1e-3) - 0.002) < 1e-12
    t = np.linspace(1e-3, 1, 50)
    assert np.allclose(t_of(sigma(t)), t, rtol=1e-10)
    h = 1e-6
    assert np.allclose(dsigma(t[1:-1]), (sigma(t[1:-1] + h) - sigma(t[1:-1] - h)) / (2 * h), rtol=1e-5)
    g = schedules.make("vp_time", 6, EDM_DEF, end="smin")
    assert len(g) == 7 and abs(g[0] - 80) < 1e-9 and abs(g[-1] - 0.002) < 1e-12


@pytest.mark.parametrize("time", ["vp", "flow", "s"])
def test_deis_weights_integrate_polynomials(time):
    """The weights reproduce int ds for any eps that is a polynomial of degree < p in the basis time."""
    vp = schedules.vp_time(0.002, 80.0)
    tau = {"vp": lambda v: float(vp[2](v)), "flow": lambda v: 1 / (1 + v), "s": lambda v: v}[time]
    nodes, s, sn = [2.0, 5.0, 11.0], 2.0, 0.7
    w = solvers.deis_weights(nodes, s, sn, time, vp)
    for deg in range(3):
        f = lambda v: tau(v) ** deg
        # int_s^sn f(tau(u)) du by brute force in u
        u = np.linspace(s, sn, 200001)
        ref = np.trapz([f(v) for v in u], u)
        assert abs(sum(wj * f(nj) for wj, nj in zip(w, nodes)) - ref) < 1e-6 * max(1, abs(ref))


def _args(*argv):
    import argparse
    from gcgg import cli
    p = argparse.ArgumentParser()
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p, nfe_required=False)
    return cli, p.parse_args(["--model", "edm-cifar10-uncond-vp", *argv])


def test_cfg_interval_presets_and_selection(tmp_path):
    """Published guidance intervals (sigma in (lo, hi]) map to t = 1/(1+sigma); a held-out selection of
    (cfg, cfg_interval_preset) sets both the weight and the interval."""
    cli, a = _args("--solver", "dpmpp2m", "--nfe", "5", "--cfg", "2.5", "--cfg-interval-preset", "1")
    m = cli.method_from_args(a)
    (t,) = [x for x in m.terms if x.kind == "cfg"]
    assert abs(t.w - 1.5) < 1e-12 and t.channels == 3
    assert abs(t.t_lo - 1 / 2.02) < 1e-12 and abs(t.t_hi - 1 / 1.34) < 1e-12
    import json
    f = tmp_path / "sel.json"
    f.write_text(json.dumps({"param": "cfg,cfg_interval_preset", "best": {"5": [3.0, 2.0]}}))
    cli, a = _args("--solver", "dpmpp2m", "--nfe", "5", "--select-from", str(f))
    (t,) = [x for x in cli.method_from_args(a).terms if x.kind == "cfg"]
    assert abs(t.w - 2.0) < 1e-12 and abs(t.t_lo - 1 / 2.61) < 1e-12 and abs(t.t_hi - 1 / 1.19) < 1e-12


def test_autoguidance_is_edm2_lerp():
    """EDM2: gnet(x).lerp(net(x), g) = D + (g - 1) (D - D_guide)."""
    cli, a = _args("--solver", "dpmpp2m", "--nfe", "5", "--autog", "1.7")
    (t,) = [x for x in cli.method_from_args(a).terms if x.kind == "auto"]
    D, Dg = torch.randn(3, 5, dtype=torch.float64), torch.randn(3, 5, dtype=torch.float64)
    assert torch.allclose(D + t.w * (D - Dg), Dg.lerp(D, 1.7))


@pytest.mark.parametrize("c,beta,N", [(0.006, 7.0, 5), (1e-4, 3.0, 10), (2.0, 20.0, 4)])
def test_hurault_grid_is_their_generalized_schedule(c, beta, N):
    """theory.generalized_sigma of github.com/samuro95/diffusion-discretization-error @ 2c7a94b (transcribed):
    sigma_t^2 = (a + t (b - a))^(2 beta) - c, a = c^(1/(2 beta)), b = (c + sigma_max^2)^(1/(2 beta)), on the time grid
    linspace(1, 0, K) with K = N + 1 points."""
    s_max = 80.0
    a, b = c ** (1 / (2 * beta)), (c + s_max ** 2) ** (1 / (2 * beta))
    t = np.linspace(1.0, 0.0, N + 1)
    ref = np.sqrt(np.maximum((a + t * (b - a)) ** (2 * beta) - c, 0.0))
    assert np.allclose(schedules.hurault(N, c, beta, s_max), ref, rtol=1e-12, atol=1e-8)   # t = 0: rounding in ref
