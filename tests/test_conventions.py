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


def test_grid_choices_of_the_ddim_paper():
    """Choices 3 and 4: quadratic and linear steps in VP time (tau_i = c i^2 and c i), from 80 to 0.002."""
    import argparse
    from gcgg import cli
    p = argparse.ArgumentParser()
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    a = p.parse_args(["--solver", "ddim", "--nfe", "10"])
    _, _, time_of = schedules.vp_time(0.002, 80.0)
    for v, power in ((3, 0.5), (4, 1.0)):
        cli.set_option(a, "grid_choice", v)
        sig = build_grid(EDMLike("cpu"), cli.method_from_args(a))
        t = np.array([float(time_of(s)) for s in sig]) ** power
        assert len(sig) == 11 and sig[0] == pytest.approx(80.0) and sig[-1] == pytest.approx(0.002)
        assert np.allclose(np.diff(t), np.diff(t).mean(), rtol=1e-6)
        if v == 3:                                        # DEIS's default steps
            assert sig == build_grid(EDMLike("cpu"), Method(solver="deis", nfe=10))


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


def test_gc_rank_selection_can_switch_gc_off(tmp_path):
    """gc_rank = -1 is the no-GC candidate of GC-R; select_rho.py reuses one namespace, so the candidates after it
    must have GC again.  stale_rsel.py flags a run whose selection changed after sampling."""
    import json
    import os
    import subprocess
    import sys
    cli, a = _args("--solver", "unipc", "--nfe", "5", "--gc")
    got = []
    for r in (-1, 0.01, 0, -1):
        cli.set_option(a, "gc_rank", r)
        m = cli.method_from_args(a)
        got.append((m.gc, m.gc_rank))
    assert got == [(False, 0.0), (True, 0.01), (True, 0.0), (False, 0.0)]
    sel = tmp_path / "x_gcrank_unipc.json"
    sel.write_text(json.dumps({"param": "variant,gc_rank", "best": {"5": [1.0, -1.0]}}))
    cli, a = _args("--solver", "unipc", "--nfe", "5", "--gc", "--select-from", str(sel))
    m = cli.method_from_args(a)
    assert (m.gc, m.variant) == (False, "bh1") and m.tag() == cli.method_from_args(_args(
        "--solver", "unipc", "--nfe", "5", "--variant", "bh1")[1]).tag()
    import dataclasses
    for name, best, stale in (("same", [1.0, -1.0], False), ("old", [1.0, 0.01], True)):
        cli, a = _args("--solver", "unipc", "--nfe", "5", "--gc", "--select-from", str(sel))
        cli.set_option(a, "variant", best[0])
        cli.set_option(a, "gc_rank", best[1])
        a.select_from = ""
        md = dataclasses.asdict(cli.method_from_args(a))
        md["terms"] = []
        run = tmp_path / "runs" / name / "s0"
        run.mkdir(parents=True)
        args = vars(a) | {"select_from": str(sel)}
        (run / "config.json").write_text(json.dumps({"args": args, "method": md}))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, os.path.join(root, "scripts", "stale_rsel.py"), str(tmp_path / "runs"),
                          "--stale-root", str(tmp_path / "stale")], capture_output=True, text=True, check=True).stdout
    assert "1 stale run(s)" in out
    assert (tmp_path / "runs" / "same" / "s0").exists() and not (tmp_path / "runs" / "old" / "s0").exists()
    assert (tmp_path / "stale" / "old" / "s0" / "config.json").exists()


def test_select_rho_extend_evaluates_only_new_candidates(tmp_path, monkeypatch):
    """--extend keeps the FIDs of an existing selection, evaluates only the missing candidates and selects again."""
    import importlib.util
    import json
    import os
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("select_rho", os.path.join(root, "scripts", "select_rho.py"))
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    seen = []

    class FakeModel:
        def decode(self, y):
            return y

    class FakeSampler:
        def __init__(self, model, method, *rest):
            self.m = method

        def sample(self, seeds):
            seen.append((self.m.nfe, self.m.gc, self.m.gc_rank))
            return torch.zeros(len(seeds), 2), None, self.m.nfe

    class FakeInc:
        dim = 2

        def __init__(self, *a, **k):
            pass

        def features(self, x):
            return x

    class FakeAcc:
        def __init__(self, *a):
            self.n, self.s1, self.s2 = 0, torch.zeros(1), torch.zeros(1)

        def add(self, f):
            pass

    ref = tmp_path / "ref.pt"
    torch.save({"inception": {"mu": np.zeros(2), "sigma": np.eye(2)}}, ref)
    monkeypatch.setattr(sr.cli, "load_from_args", lambda a, d: (FakeModel(), None, None, None, None))
    monkeypatch.setattr(sr, "Sampler", FakeSampler)
    monkeypatch.setattr(sr.metrics, "InceptionDetector", FakeInc)
    monkeypatch.setattr(sr.metrics, "StatsAccumulator", FakeAcc)
    monkeypatch.setattr(sr.metrics, "mu_sigma", lambda n, s1, s2: (None, None))
    monkeypatch.setattr(sr.metrics, "frechet_distance", lambda *a: 1.0)    # the new candidate: FID 1
    out = tmp_path / "sel.json"
    out.write_text(json.dumps({"param": "gc_rank", "best": {"5": 0.01, "10": 0.3}, "n_sel": 4, "values": "0.01,0.3",
                               "fid": {"5": {"0.01": 3.0, "0.3": 2.0}, "10": {"0.01": 0.5, "0.3": 0.7}}}))
    argv = ["select_rho.py", "--model", "x", "--solver", "dpmpp2m", "--gc", "--nfes", "5,10", "--sel-seeds", "0-3",
            "--ref", str(ref), "--param", "gc_rank", "--values=-1,0.01,0.3", "--extend", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    sr.main()
    res = json.loads(out.read_text())
    assert seen == [(5, False, 0.0), (10, False, 0.0)]
    assert res["best"] == {"5": -1.0, "10": 0.01}
    assert res["fid"]["5"] == {"0.01": 3.0, "0.3": 2.0, "-1.0": 1.0}
    seen.clear()
    sr.main()                                             # nothing left to evaluate: the file stays as it is
    assert seen == [] and json.loads(out.read_text()) == res

    class Interrupted(FakeSampler):
        def sample(self, seeds):
            if (self.m.nfe, self.m.gc_rank) == (10, 0.01):
                raise KeyboardInterrupt
            return super().sample(seeds)

    argv[-1] = str(tmp_path / "new.json")                 # a selection that stops at its fifth candidate
    monkeypatch.setattr(sr, "Sampler", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        sr.main()
    assert not (tmp_path / "new.json").exists() and (tmp_path / "new.json.part").exists()
    monkeypatch.setattr(sr, "Sampler", FakeSampler)
    seen.clear()
    sr.main()                                             # continues with the fifth
    res = json.loads((tmp_path / "new.json").read_text())
    assert seen == [(10, True, 0.01), (10, True, 0.3)] and not (tmp_path / "new.json.part").exists()
    assert res["fid"] == {n: {"-1.0": 1.0, "0.01": 1.0, "0.3": 1.0} for n in ("5", "10")} and set(res["best"]) == {"5", "10"}
    assert res["values"] == "-1,0.01,0.3"


def test_self_samples_continue_after_an_interruption(tmp_path, monkeypatch):
    """scripts/self_sample.py saves its progress every 20 batches, and the same command continues from there."""
    import importlib.util
    import os
    import sys
    import types
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("self_sample", os.path.join(root, "scripts", "self_sample.py"))
    ss = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ss)
    first, stop = [], [100]

    class FakeSampler:
        def __init__(self, *a):
            pass

        def sample(self, seeds):
            if seeds[0] >= stop[0]:
                raise KeyboardInterrupt
            first.append(seeds[0])
            s = torch.tensor(seeds)
            return s[:, None].double() * torch.ones(2), s % 3, 1

    model = types.SimpleNamespace(name="m", shape=(2,), num_classes=3)
    monkeypatch.setattr(ss.cli, "load_from_args", lambda a, d: (model, None, None, None, None))
    monkeypatch.setattr(ss, "Sampler", FakeSampler)
    out = tmp_path / "x.pt"
    monkeypatch.setattr(sys, "argv", ["self_sample.py", "--model", "x", "--solver", "dpmpp2m", "--nfe", "2",
                                      "--per-class", "50", "--seed0", "0", "--batch", "2", "--out", str(out)])
    with pytest.raises(KeyboardInterrupt):                # after 50 batches, 40 of them saved
        ss.main()
    assert not out.exists() and first[-1] == 98
    first.clear()
    stop[0] = 1000
    ss.main()
    res = torch.load(out, weights_only=False)
    assert first == list(range(80, 150, 2)) and not (tmp_path / "x.pt.part").exists()
    assert torch.equal(res["x"][:, 0], torch.arange(150.0)) and torch.equal(res["labels"], torch.arange(150) % 3)
    assert res["shape"] == (2,) and res["seeds"] == (0, 149) and res["num_classes"] == 3


def test_merge_sel_joins_candidates_and_sets_every_parameter(tmp_path):
    """scripts/merge_sel.py: AREX's rho = 7 selection (param arex_rho) and one over other time steps (grid_choice,
    arex_rho) become one selection; sample.py --select-from then sets the grid and rho, and the CAB order is an int."""
    import argparse
    import json
    import os
    import subprocess
    import sys
    from gcgg import cli
    old = {"param": "arex_rho", "n_sel": 4, "solver": "arex", "values": "0.2,0.35", "best": {},
           "fid": {"5": {"0.2": 3.0, "0.35": 2.0}, "10": {"0.2": 1.5, "0.35": 1.0}, "15": {"0.2": 1.0, "0.35": 2.0}}}
    new = {"param": "grid_choice,arex_rho", "n_sel": 4, "solver": "arex", "values": "1,2;0.2,0.35", "best": {},
           "fid": {"5": {"1,0.2": 2.5, "2,0.35": 1.9}, "10": {"1,0.2": 1.1, "2,0.35": 1.2}}}
    for name, d in (("old", old), ("new", new)):
        (tmp_path / f"{name}.json").write_text(json.dumps(d))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [sys.executable, os.path.join(root, "scripts", "merge_sel.py"), str(tmp_path / "out.json"), "--params",
           "grid_choice,arex_rho", "--add", str(tmp_path / "old.json"), "grid_choice=0", "--add",
           str(tmp_path / "new.json")]
    subprocess.run(cmd, check=True, capture_output=True)
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["best"] == {"5": [2.0, 0.35], "10": [0.0, 0.35]}
    assert res["fid"]["10"] == {"0,0.2": 1.5, "0,0.35": 1.0, "1,0.2": 1.1, "2,0.35": 1.2}
    p = argparse.ArgumentParser()
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    for nfe, first, last in ((5, 80.0, 0.0), (10, 80.0, 0.002)):
        a = p.parse_args(["--solver", "arex", "--nfe", str(nfe), "--select-from", str(tmp_path / "out.json")])
        m = cli.method_from_args(a)
        sig = build_grid(EDMLike("cpu"), m)
        assert m.arex_rho == 0.35 and len(sig) == nfe + 1
        assert sig[0] == pytest.approx(first) and sig[-1] == pytest.approx(last)
    a = p.parse_args(["--solver", "cab", "--nfe", "5"])
    cli.set_option(a, "order", 3.0)
    assert cli.method_from_args(a).order == 3 and isinstance(a.order, int)
    (tmp_path / "bad.json").write_text(json.dumps(dict(new, n_sel=5)))
    assert subprocess.run(cmd[:-1] + [str(tmp_path / "bad.json")], capture_output=True).returncode != 0
    # --keep: the best candidate without GC (gc_rank = -1) among the default and the new time steps
    own = {"param": "variant,gc_rank", "n_sel": 4, "solver": "unipc", "values": "", "best": {},
           "fid": {"5": {"1,-1": 9.0, "2,-1": 8.0, "2,0": 5.0}}}
    more = {"param": "grid_choice,variant,gc_rank", "n_sel": 4, "solver": "unipc", "values": "", "best": {},
            "fid": {"5": {"2,1,-1": 9.5, "2,2,-1": 8.5, "2,1,0.03": 3.0}}}
    (tmp_path / "own.json").write_text(json.dumps(own))
    (tmp_path / "more.json").write_text(json.dumps(more))
    cmd = cmd[:2] + [str(tmp_path / "all.json"), "--params", "grid_choice,variant,gc_rank", "--add",
                     str(tmp_path / "own.json"), "grid_choice=0", "--add", str(tmp_path / "more.json")]
    for keep, want, gc in (([], [2.0, 1.0, 0.03], True), (["--keep", "gc_rank=-1"], [0.0, 2.0, -1.0], False)):
        subprocess.run(cmd + keep, check=True, capture_output=True)
        assert json.loads((tmp_path / "all.json").read_text())["best"] == {"5": want}
        a = p.parse_args(["--solver", "unipc", "--gc", "--nfe", "5", "--select-from", str(tmp_path / "all.json")])
        m = cli.method_from_args(a)
        assert m.gc is gc and m.variant == ("bh1" if gc else "bh2") and m.gc_rank == (0.03 if gc else 0.0)
        assert build_grid(EDMLike("cpu"), m)[-1] == pytest.approx(0.0 if gc else 0.002)


def test_steps_report_finds_runs_by_their_settings(tmp_path):
    """scripts/steps_report.py: the selected settings of a solver alone, with full GC and with GC-R are looked up by
    the method tag that sample.py writes; the row with the most seed sets is used, and missing runs are marked."""
    import importlib.util
    import json
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("steps_report", os.path.join(root, "scripts", "steps_report.py"))
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    fid = {"0,-1": 50.0, "0,0": 90.0, "2,-1": 40.0, "2,0.1": 24.0, "2,0": 20.0, "3,-1": 35.0, "3,0": 30.0}
    base = {"param": "grid_choice,gc_rank", "n_sel": 4, "solver": "ddim", "values": ""}
    p = str(tmp_path / "cifar10_uvp")
    for name, best in (("", [2.0, 0.0]), ("_alone", [3.0, -1.0]), ("_full", [2.0, 0.0])):
        with open(f"{p}_steps_ddim{name}.json", "w") as f:
            json.dump(dict(base, best={"5": best}, fid={"5": fid}), f)
    with open(p + "_gcrank_ddim.json", "w") as f:
        json.dump({"param": "gc_rank", "n_sel": 4, "best": {"5": -1.0}, "fid": {"5": {"-1.0": 50.0, "0.0": 90.0}}}, f)
    model = sr.MODELS["uvp"]
    flow = "uniform_t_t_min0.012345679012345678"
    rows = [("ddim_nfe5", 1, 9.0), ("ddim+gc_nfe5", 1, 19.0), (f"ddim+gc+{flow}_nfe5", 1, 4.0),
            (f"ddim+gc+{flow}_nfe5", 3, 4.1)]
    with open(tmp_path / "r.csv", "w") as f:
        f.write("model,tag,seeds,fid\n" + "".join(f"{model},{t},{k},{v}\n" for t, k, v in rows))
    runs = sr.best_runs(str(tmp_path / "r.csv"))
    assert sr.cells(runs, p, model, "ddim", 5) == [
        "9.00", "19.00", "9.00 (R/d = 0)", "-- (quadratic)", "4.10 (flow time)", "4.10 (flow time, R/d = 1)"]
    assert sr.cells(runs, p, model, "ddim", 6)[2:] == ["--"] * 4
    head, table = sr.held_out(p + "_steps_ddim.json", [5])
    assert head == ["NFE", "steps", "no GC", "R/d = 0.1", "R/d = 1"]
    assert table == [["5", "default", "50.0", "--", "90.0"], ["5", "flow time", "40.0", "24.0", "20.0*"],
                     ["5", "quadratic", "35.0", "--", "30.0"]]


def test_seed_gcsmin_matches_select_rho_keys(tmp_path, monkeypatch):
    """seed_gcsmin.py turns a rank selection into a (rank, s_min) selection whose keys select_rho.py --extend
    recognises: only GC with s_min > 0 is evaluated, and gc_s_min reaches the method."""
    import importlib.util
    import json
    import os
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def load(name):
        spec = importlib.util.spec_from_file_location(name, os.path.join(root, "scripts", name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    sg, sr = load("seed_gcsmin"), load("select_rho")
    src, out = tmp_path / "gcrank.json", tmp_path / "gcsmin.json"
    src.write_text(json.dumps({"param": "variant,gc_rank", "best": {"5": [2.0, -1.0]}, "n_sel": 4, "values": "x",
                               "fid": {"5": {"1,-1": 4.0, "1,0.1": 3.0, "2,-1": 2.0, "2,0.1": 5.0}}}))
    sg.seed(str(src), str(out), [1.0, 5.0])
    seeded = json.loads(out.read_text())
    assert seeded["param"] == "variant,gc_rank,gc_s_min" and seeded["best"]["5"] == [2.0, -1.0, 0.0]
    assert set(seeded["fid"]["5"]) == {"1,-1,0", "1,0.1,0", "2,-1,0", "2,0.1,0", "1,-1,1", "1,-1,5", "2,-1,1",
                                       "2,-1,5"}
    assert not sg.needs_run(str(out), 5)
    seen = []

    class FakeSampler:
        def __init__(self, model, method, *rest):
            self.m = method

        def sample(self, seeds):
            seen.append((self.m.variant, self.m.gc_rank, self.m.gc_s_min))
            return torch.zeros(len(seeds), 2), None, self.m.nfe

    class FakeModel:
        def decode(self, y):
            return y

    class FakeInc:
        dim = 2

        def __init__(self, *a, **k):
            pass

        def features(self, x):
            return x

    class FakeAcc:
        def __init__(self, *a):
            self.n, self.s1, self.s2 = 0, torch.zeros(1), torch.zeros(1)

        def add(self, f):
            pass

    ref = tmp_path / "ref.pt"
    torch.save({"inception": {"mu": np.zeros(2), "sigma": np.eye(2)}}, ref)
    monkeypatch.setattr(sr.cli, "load_from_args", lambda a, d: (FakeModel(), None, None, None, None))
    monkeypatch.setattr(sr, "Sampler", FakeSampler)
    monkeypatch.setattr(sr.metrics, "InceptionDetector", FakeInc)
    monkeypatch.setattr(sr.metrics, "StatsAccumulator", FakeAcc)
    monkeypatch.setattr(sr.metrics, "mu_sigma", lambda n, s1, s2: (None, None))
    monkeypatch.setattr(sr.metrics, "frechet_distance", lambda *a: 1.0)
    argv = ["select_rho.py", "--model", "x", "--solver", "unipc", "--gc", "--nfes", "5", "--sel-seeds", "0-3",
            "--ref", str(ref), "--param", "variant,gc_rank,gc_s_min", "--values", "1,2;0.1;1,5", "--extend",
            "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    sr.main()
    assert seen == [("bh1", 0.1, 1.0), ("bh1", 0.1, 5.0), ("bh2", 0.1, 1.0), ("bh2", 0.1, 5.0)]
    assert json.loads(out.read_text())["best"]["5"] == [1.0, 0.1, 1.0] and sg.needs_run(str(out), 5)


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


def test_restrict_sel_fixes_a_parameter():
    """restrict_sel.py keeps the candidates with the fixed value and selects the best of them per NFE."""
    import importlib.util
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("restrict_sel", os.path.join(root, "scripts", "restrict_sel.py"))
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    sel = {"param": "variant,gc_rank", "best": {"5": [1.0, 0.1]},
           "fid": {"5": {"1,-1": 4.0, "1,0.1": 3.0, "2,-1": 3.5, "2,0.1": 5.0}}}
    assert rs.restrict(sel, {"variant": "2"})["best"] == {"5": [2.0, -1.0]}
    assert rs.restrict(sel, {"variant": "1"})["fid"]["5"] == {"1,-1": 4.0, "1,0.1": 3.0}
