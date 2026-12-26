"""Equivalence with the OFFICIAL code of the baselines, imported from the authors' repositories (cloned by
setup_third_party.sh into third_party/ at pinned commits), not re-typed.  Each test is skipped when its repository is
missing.  Toy model: a Gaussian mixture with its exact denoiser, so both implementations see the same network."""
import ast
import importlib.util
import math
import os
import sys
import types

import numpy as np
import pytest
import torch

from gcgg import schedules, solvers
from helpers import random_mixture

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")


def repo_file(*parts):
    path = os.path.join(ROOT, *parts)
    if not os.path.isfile(path):
        pytest.skip(f"official code not found: {path} (run setup_third_party.sh)")
    return path


def load_function(path, name, namespace):
    """The top-level function `name` of `path`, compiled from the file's own source (the rest of the file, e.g. its
    imports of the EDM repository, is not executed)."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    mod = ast.Module(body=[node], type_ignores=[])
    ns = dict(namespace)
    exec(compile(mod, path, "exec"), ns)
    return ns[name]


# ------------------------------------------------------------------ CAB (github.com/Anuska-Roy/CAB @ 941180a)

class _EDMNet:
    """The interface of an EDM network that cab_sampler uses."""
    sigma_min, sigma_max = 0.002, 80.0

    def __init__(self, gmm):
        self.gmm = gmm

    def round_sigma(self, s):
        return s

    def __call__(self, x, sigma, class_labels=None):
        return self.gmm.denoise(x.to(torch.float64), float(sigma))


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("theta", [0.0, 0.9, 1.0])
@pytest.mark.parametrize("N", [3, 4, 5, 8, 12])
def test_cab_matches_official_edm(order, theta, N):
    cab_sampler = load_function(repo_file("CAB", "generate_cab.py"), "cab_sampler", {"torch": torch, "np": np})
    gmm = random_mixture(d=4, seed=11)
    lat = torch.randn(5, 4, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    ref = cab_sampler(_EDMNet(gmm), lat, num_steps=N, order=order, theta=theta)
    sig = schedules.cab_edm(N, 0.002, 80.0)
    assert len(sig) == N + 1
    out = solvers.cab(gmm.denoise, lat * 80.0, sig, order=order, gamma=theta)
    assert torch.allclose(out, ref, rtol=1e-9, atol=1e-9), float((out - ref).abs().max())


def _load_cab_scheduler():
    pytest.importorskip("diffusers")
    path = repo_file("CAB", "scheduling_cab.py")
    name = "diffusers.schedulers.scheduling_cab_official"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.CABScheduler


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("theta", [0.0, 0.9])
@pytest.mark.parametrize("N", [3, 5, 8])
def test_cab_matches_official_flow(order, theta, N):
    """Flow-matching models: the official diffusers scheduler (prediction_type='flow_prediction'), run on the same
    sigma = 1 - t levels, against solvers.cab(flow_start=True) in the VE coordinates y = x / (1 - sigma)."""
    CABScheduler = _load_cab_scheduler()
    gmm = random_mixture(d=4, seed=12)
    sch = CABScheduler(solver_order=order, theta=theta)
    sig_fm = np.linspace(0.97, 0.0, N + 1)            # sigma levels, last 0
    sch.sigmas = torch.tensor(sig_fm, dtype=torch.float32)
    sch.timesteps = sch.sigmas[:-1] * 1000
    sch._step_index = 0
    x0 = torch.randn(5, 4, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    x = x0.to(torch.float32)
    for i in range(N):
        sg = float(sch.sigmas[i])
        s = sg / (1 - sg)
        y = x.to(torch.float64) / (1 - sg)
        D = gmm.denoise(y, s)
        v = (y - D) / s - D                              # diffusers flow velocity eps - x0
        x = sch.step(v.to(torch.float32), sch.timesteps[i], x).prev_sample
    s_levels = [float(v) / (1 - float(v)) for v in sch.sigmas.to(torch.float64)]
    out = solvers.cab(gmm.denoise, x0 / (1 - float(sch.sigmas[0])), s_levels, order=order, gamma=theta,
                      flow_start=True)
    assert torch.allclose(out.to(torch.float32), x, rtol=2e-4, atol=2e-4), float((out - x.to(torch.float64)).abs().max())


# ------------------------------------------------ EDM baselines of DPM-Solver-v3 (github.com/thu-ml/DPM-Solver-v3 @ b615d70)
# codebases/edm/samplers/{dpm_solver,uni_pc,heun}.py with NoiseScheduleEDM: the code that produced the published EDM
# CIFAR-10 numbers of DPM-Solver++, UniPC and Heun (DPM-Solver-v3, Table 1; settings of codebases/edm/sample.sh).

def _v3_samplers():
    base = os.path.join(ROOT, "DPM-Solver-v3", "codebases", "edm")
    repo_file("DPM-Solver-v3", "codebases", "edm", "samplers", "dpm_solver.py")
    if base not in sys.path:
        sys.path.insert(0, base)
    mods = {k: importlib.import_module(f"samplers.{k}") for k in ("dpm_solver", "uni_pc", "heun", "utils")}
    return mods


def _eps_fn(gmm):
    def model_fn(x, t):
        s = float(t.reshape(-1)[0])
        return (x - gmm.denoise(x, s)) / s
    return model_fn


EDM_DEF = {"s_min": 0.002, "s_max": 80.0, "rho": 7.0}


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("N", [3, 4, 5, 6, 8, 10, 12, 20])
def test_dpmpp_matches_dpmv3_edm_baseline(order, N):
    m = _v3_samplers()
    gmm = random_mixture(d=4, seed=21)
    z = 80.0 * torch.randn(5, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    ref = m["dpm_solver"].DPM_Solver(m["utils"].NoiseScheduleEDM(), algorithm_type="dpmsolver++").sample(
        _eps_fn(gmm), z.clone(), steps=N, t_start=80.0, t_end=0.002, order=order, skip_type="logSNR",
        lower_order_final=True, denoise_to_zero=False)
    sig = schedules.make("logsnr", N, EDM_DEF, end="smin")
    out = solvers.dpmpp(gmm.denoise, z, sig, order=order)
    assert torch.allclose(out, ref, rtol=1e-7, atol=1e-7), float((out - ref).abs().max())


@pytest.mark.parametrize("variant", ["bh1", "bh2"])
@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("N", [3, 4, 5, 6, 8, 10, 12, 20])
def test_unipc_matches_dpmv3_edm_baseline(variant, order, N):
    m = _v3_samplers()
    gmm = random_mixture(d=4, seed=22)
    z = 80.0 * torch.randn(5, 4, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    # their uni_pc.py contracts image tensors ("k,bkchw->bchw"): run it on (B, 1, 2, 2) images of the 4-d vectors
    eps = _eps_fn(gmm)

    def eps_img(x, t):
        return eps(x.reshape(x.shape[0], -1), t).reshape(x.shape)
    ref = m["uni_pc"].UniPC(m["utils"].NoiseScheduleEDM(), algorithm_type="data_prediction", variant=variant).sample(
        eps_img, z.clone().reshape(5, 1, 2, 2), steps=N, t_start=80.0, t_end=0.002, order=order, skip_type="logSNR",
        lower_order_final=True, denoise_to_zero=False).reshape(5, 4)
    sig = schedules.make("logsnr", N, EDM_DEF, end="smin")
    out = solvers.unipc(gmm.denoise, z, sig, order=order, variant=variant)
    assert torch.allclose(out, ref, rtol=1e-7, atol=1e-7), float((out - ref).abs().max())


@pytest.mark.parametrize("nfe", [4, 5, 6, 8, 9, 10, 15, 20])
def test_heun_matches_dpmv3_edm_baseline(nfe):
    """The sampler's Heun grid (sampling.build_grid) against heun.py: even NFE = NFE/2 Heun steps to 0.002, odd NFE
    adds EDM's Euler step to 0."""
    from gcgg.sampling import Method, build_grid
    from gcgg.models.base import DiffusionModel

    class EDMLike(DiffusionModel):
        default_grid = "edm"
        grid_defaults = dict(EDM_DEF)
    m = _v3_samplers()
    gmm = random_mixture(d=4, seed=23)
    z = 80.0 * torch.randn(5, 4, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    ref = m["heun"].Heun(m["utils"].NoiseScheduleEDM()).sample(_eps_fn(gmm), z.clone(), steps=nfe, t_start=80.0,
                                                               t_end=0.002, skip_type="edm")
    sig = build_grid(EDMLike("cpu"), Method(solver="heun", nfe=nfe))
    calls = [0]

    def den(y, s):
        calls[0] += 1
        return gmm.denoise(y, s)
    out = solvers.heun(den, z, sig)
    assert calls[0] == nfe
    assert torch.allclose(out, ref, rtol=1e-7, atol=1e-7), float((out - ref).abs().max())


# ------------------------------------------ diff-sampler (github.com/zju-pi/diff-sampler @ 12513d1, diff-solvers-main)
# The EDM-format samplers behind the CIFAR-10 table of its README (Euler, Heun, DEIS-tAB3, iPNDM-4; polynomial
# rho = 7 grid, DEIS on time_uniform rho = 2, num_steps = NFE + 1 time points, no denoising step).

def _diff_solvers():
    base = os.path.join(ROOT, "diff-sampler", "diff-solvers-main")
    repo_file("diff-sampler", "diff-solvers-main", "solvers.py")
    if base not in sys.path:
        sys.path.insert(0, base)
    utils = importlib.import_module("solver_utils")
    spec = importlib.util.spec_from_file_location("diff_sampler_solvers", os.path.join(base, "solvers.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, utils


class _DSNet:
    def __init__(self, gmm):
        self.gmm = gmm

    def __call__(self, x, t, class_labels=None):
        return self.gmm.denoise(x.to(torch.float64), float(t))




def _edm_model():
    from gcgg.models.base import DiffusionModel

    class EDMLike(DiffusionModel):
        default_grid = "edm"
        grid_defaults = {"s_min": 0.002, "s_max": 80.0, "rho": 7.0}
    return EDMLike("cpu")


def _run_ours(solver, nfe, gmm, z, **kw):
    from gcgg.sampling import Method, build_grid, deis_options
    model = _edm_model()
    m = Method(solver=solver, nfe=nfe, **kw)
    sig = build_grid(model, m)
    opts = deis_options(model, m) if solver == "deis" else {}
    if m.order:
        opts["order"] = m.order
    calls = [0]

    def den(y, s):
        calls[0] += 1
        return gmm.denoise(y, s)
    out = solvers.run(solver, den, z * sig[0], sig, **opts)
    return out, sig, calls[0]


@pytest.mark.parametrize("nfe", [3, 4, 5, 6, 8, 10, 15])
@pytest.mark.parametrize("order", [2, 3, 4])                  # number of nodes: tAB1, tAB2 (our default), tAB3 (README)
def test_deis_matches_diff_sampler(nfe, order):
    ds, ut = _diff_solvers()
    gmm = random_mixture(d=4, seed=41)
    z = torch.randn(5, 4, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        t_steps = ut.get_schedule(nfe + 1, 0.002, 80.0, schedule_type="time_uniform", schedule_rho=2)
        C = ut.get_deis_coeff_list(t_steps, order, deis_mode="tab")
        ref = ds.deis_sampler(_DSNet(gmm), z, num_steps=nfe + 1, max_order=order, coeff_list=C, t_steps=t_steps)
    finally:
        torch.set_default_dtype(old)
    out, sig, calls = _run_ours("deis", nfe, gmm, z, order=order)
    assert calls == nfe
    assert np.allclose(sig, t_steps.numpy(), rtol=1e-6)
    # their weights are a 10^4-point Riemann sum, ours 64-point Gauss-Legendre
    assert torch.allclose(out, ref, rtol=2e-3, atol=2e-3), float((out - ref).abs().max())


@pytest.mark.parametrize("nfe", [3, 4, 5, 6, 8, 10, 15])
@pytest.mark.parametrize("solver,fn", [("ipndm", "ipndm_sampler"), ("ddim", "euler_sampler")])
def test_ipndm_and_euler_match_diff_sampler(nfe, solver, fn):
    ds, ut = _diff_solvers()
    gmm = random_mixture(d=4, seed=42)
    z = torch.randn(5, 4, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ref = getattr(ds, fn)(_DSNet(gmm), z, num_steps=nfe + 1, sigma_min=0.002, sigma_max=80.0,
                              schedule_type="polynomial", schedule_rho=7, max_order=4)
    finally:
        torch.set_default_dtype(old)
    out, _, calls = _run_ours(solver, nfe, gmm, z, order=4 if solver == "ipndm" else 0)
    assert calls == nfe
    assert torch.allclose(out, ref, rtol=1e-8, atol=1e-8), float((out - ref).abs().max())


@pytest.mark.parametrize("nfe", [4, 6, 8, 10, 20])
def test_heun_matches_diff_sampler(nfe):
    ds, ut = _diff_solvers()
    gmm = random_mixture(d=4, seed=43)
    z = torch.randn(5, 4, generator=torch.Generator().manual_seed(10), dtype=torch.float64)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ref = ds.heun_sampler(_DSNet(gmm), z, num_steps=nfe // 2 + 1, sigma_min=0.002, sigma_max=80.0,
                              schedule_type="polynomial", schedule_rho=7)
    finally:
        torch.set_default_dtype(old)
    out, _, calls = _run_ours("heun", nfe, gmm, z)
    assert calls == nfe
    assert torch.allclose(out, ref, rtol=1e-8, atol=1e-8), float((out - ref).abs().max())
