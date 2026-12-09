"""Integration on CPU with a toy model: Sampler (every method family), the rank-file runner, evaluate, schedules,
bases, guidance and model conversions."""
import json
import math
import os

import numpy as np
import pytest
import torch

from gcgg import arex, gaussian, metrics, runner, schedules, solvers, utils
from gcgg.guidance import Guided, Term, parse_interval
from gcgg.models.base import DiffusionModel, FlowModel
from gcgg.models.toy import GaussianMixture
from gcgg.sampling import Method, Sampler, make_centers
from helpers import moment_model, random_gaussian, random_mixture


class ToyImageModel(GaussianMixture):
    """A mixture in a (3, 4, 4) image space with class labels = component index."""
    num_classes = 2
    supports_cfg = True

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        d = 48
        means = 0.3 * torch.randn(2, d, generator=g)
        covs = torch.stack([torch.diag(torch.rand(d, generator=g) * 0.1 + 0.01) for _ in range(2)])
        super().__init__([0.5, 0.5], means, covs)
        self.shape = (3, 4, 4)
        self.name = "toy-image"

    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        if labels is None or uncond:
            return super().denoise(y, s)
        out = torch.empty_like(y)
        for k in range(2):
            idx = labels == k
            if idx.any():
                sub = GaussianMixture([1.0], self.m[k:k + 1], self.C[k:k + 1])
                out[idx] = sub.denoise(y[idx], s)
        self.rows += y.shape[0]
        return out

    def decode(self, y):
        return self.to_uint8(y.reshape(-1, *self.shape))


def _stats(model):
    mu, cov = model.moments()
    st = gaussian.stats_from_moments(mu, cov, model.shape, class_means=model.m.to(torch.float32),
                                     within=model.C.mean(0))
    return st


@pytest.mark.parametrize("method", [
    Method(solver="dpmpp2m", nfe=5), Method(solver="dpmpp2m", gc=True, nfe=5),
    Method(solver="dpmpp2m", gc=True, gc_final=True, nfe=6, terms=[Term("gg", 0.1, 0.1, 0.7)]),
    Method(solver="unipc", gc=True, nfe=5), Method(solver="heun", gc=True, nfe=5), Method(solver="ipndm", nfe=4),
    Method(solver="deis", gc=True, nfe=4), Method(solver="cab", gc=True, nfe=6), Method(solver="addim", nfe=5),
    Method(solver="ge2m", nfe=5), Method(solver="ddim_eta", gc=True, nfe=5, eta=0.5),
    Method(solver="ddim", nfe=5, prior="gauss"), Method(solver="dpmpp2m", nfe=5, teleport=5.0),
    Method(solver="dpmpp2m", nfe=5, terms=[Term("mean", 0.2)], center="class"),
    Method(solver="dpmpp2m", nfe=5, terms=[Term("cfg", 0.5, channels=2)], center="cfg"),
    Method(solver="arex", nfe=5, arex_scheme="ab3", arex_rho=0.2),
    Method(solver="arex", nfe=5, arex_scheme="ab2", arex_center="alpha"),
    Method(solver="dpmpp3m", nfe=5, grid="logsnr"), Method(solver="dpmpp2m", nfe=5, grid="hurault:c=0.01,beta=5"),
    Method(solver="cas", nfe=6, cas_block=2, cas_first_var=0.0), Method(solver="cas", nfe=6, cas_block=2, cas_jvp="fd"),
])
def test_sampler_methods(method):
    model = ToyImageModel()
    G = gaussian.build(_stats(model), kind="full", cond=True, basis_dtype=torch.float64)
    sampler = Sampler(model, method, G, labels="balanced", alpha=0.5 if method.arex_center == "alpha" else None)
    y, labels, nfe = sampler.sample(list(range(8)))
    assert y.shape == (8, 48) and torch.isfinite(y).all()
    N = solvers.steps_for_nfe(method.solver, method.nfe, method.cas_first_var, method.final_mean)
    want = solvers.cas_cost(N, method.cas_first_var, method.final_mean) if method.solver == "cas" \
        else solvers.nfe_of(method.solver, N)
    assert nfe == want or method.solver == "arex"
    if method.solver == "cas":
        assert method.nfe - 1 <= nfe <= method.nfe                # CAS uses its whole budget (2 per step)
    assert labels.tolist() == [i % 2 for i in range(8)]
    y2, _, _ = sampler.sample(list(range(4, 8)))                # per-sample seeds: batch independent
    if method.solver != "ddim_eta":
        assert torch.allclose(y2, y[4:], atol=1e-12)


def test_runner_and_evaluate(tmp_path):
    model = ToyImageModel()
    G = gaussian.build(_stats(model), kind="full", cond=True)
    sampler = Sampler(model, Method(solver="dpmpp2m", gc=True, nfe=5), G)
    out = str(tmp_path / "run")
    os.makedirs(out)
    seeds = list(range(20))
    utils.save_json({"n_seeds": 20}, os.path.join(out, "config.json"))
    for r in range(2):
        runner.run(sampler.sample, model, seeds[r::2], out, r, 2, 8, [], "toy", save_grid=4 if r == 0 else 0)
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import evaluate
    res = evaluate.evaluate_run(out, {}, pr=False)
    assert res["n"] == 20 and res["nfe"] == 5
    assert os.path.isfile(os.path.join(out, "grid.png"))


def test_schedules():
    s = schedules.edm(18, 0.002, 80.0)
    assert len(s) == 19 and s[-1] == 0.0 and abs(s[0] - 80) < 1e-12 and abs(s[-2] - 0.002) < 1e-12
    u = schedules.uniform_t(10, 1e-3)
    t = [1 / (1 + v) for v in u]
    assert np.allclose(t, np.linspace(1e-3, 1.0, 11), atol=1e-14)
    abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
    q = schedules.quad(6, abar)
    assert abs(q[0] - 25.7) < 0.1 and abs(q[-2] - 0.01) < 1e-3
    c = schedules.cab_edm(5)
    e6 = schedules.edm(6)
    assert c[:-1] == e6[:-2] and c[-1] == 0.0
    h = schedules.hurault(8, 0.01, 6.0, 80.0)
    assert abs(h[0] - 80.0) < 1e-9 and all(a > b for a, b in zip(h[:-1], h[1:]))
    assert schedules.make("list:3,1,0.5", 3) == [3.0, 1.0, 0.5, 0.0]


def test_bases_orthonormal():
    G, mean, cov = random_gaussian(d=12, seed=2, shape=(3, 2, 2))
    g = torch.Generator().manual_seed(0)
    v = torch.randn(5, 12, generator=g)
    e = torch.rand(2, 2, 3, generator=g)
    V = torch.linalg.qr(torch.randn(2, 2, 3, 3, generator=g))[0]
    dct = gaussian.DCT(mean, e, V, (3, 2, 2), basis_dtype=torch.float64)
    assert torch.allclose(dct.inv(dct.fwd(v)), v, atol=1e-12)
    assert torch.allclose(dct.fwd(v).norm(dim=1), v.norm(dim=1), atol=1e-12)
    lr = gaussian.from_moments(mean, cov, (3, 2, 2), kind="lowrank", rank=3, basis_dtype=torch.float64)
    assert torch.allclose(lr.inv(lr.fwd(v)), v, atol=1e-12)
    # low-rank spectral functions act as lam_k on the top-k subspace and as the tail elsewhere
    f = lr.spectral(v, torch.sqrt(lr.lam + 1.0))
    Ck = (lr.Uk * lr.lam[:3]) @ lr.Uk.T + lr.tail * (torch.eye(12) - lr.Uk @ lr.Uk.T)
    w, Q = torch.linalg.eigh(Ck + torch.eye(12))
    assert torch.allclose(f, v @ (Q * w.sqrt()) @ Q.T, atol=1e-10)


def test_guidance_terms():
    model = ToyImageModel()
    G = gaussian.build(_stats(model), kind="full", cond=True, basis_dtype=torch.float64)
    lab = torch.tensor([0, 1, 0])
    c = make_centers(G, lab, 3, "class")
    y = torch.randn(3, 48, generator=torch.Generator().manual_seed(1))
    D = model.denoise(y, 2.0, lab)
    den = Guided(model, lab, [Term("gg", 0.3, 0.1, 0.7)], G, c)
    assert torch.allclose(den(y, 2.0), D + 0.3 * (D - G.denoise(y, 2.0, c)))        # t = 1/3 inside
    assert torch.allclose(den(y, 20.0), model.denoise(y, 20.0, lab))                # t = 1/21 outside
    cfg = Guided(model, lab, [Term("cfg", 0.5, channels=2)], G, c)
    Dc, Du = model.denoise_cfg(y, 2.0, lab)
    want = (Dc + 0.5 * (Dc - Du)).reshape(3, 3, -1)
    want[:, 2] = Dc.reshape(3, 3, -1)[:, 2]
    assert torch.allclose(cfg(y, 2.0), want.reshape(3, -1))
    assert parse_interval("sigma:0.43,9") == (0.1, 1 / 1.43)


def test_flow_model_conversion():
    gmm = random_mixture(d=4, seed=5)

    class Vel(FlowModel):
        shape = (4,)

        def velocity(self, x, t, labels=None, uncond=False, perturb=False):
            return (gmm.denoise(x / t, (1 - t) / t) - x) / (1 - t)

    m = Vel("cpu")
    y = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
    for s in (0.05, 1.0, 30.0):
        assert torch.allclose(m.denoise(y, s), gmm.denoise(y, s), atol=1e-10)
    assert m.prior_scale(999.0) == 1000.0


def test_metrics_helpers():
    g = np.random.default_rng(0)
    a = g.standard_normal((4000, 3))
    mu, sg = a.mean(0), np.cov(a, rowvar=False)
    assert metrics.frechet_distance(mu, sg, mu, sg) < 1e-8
    acc = metrics.StatsAccumulator(3, "cpu")
    acc.add(torch.as_tensor(a[:1000]))
    acc.add(torch.as_tensor(a[1000:]))
    m2, s2 = metrics.mu_sigma(acc.n, acc.s1, acc.s2)
    assert np.allclose(m2, mu) and np.allclose(s2, sg)
    p = np.full((100, 10), 0.1)
    assert abs(metrics.inception_score(p)[0] - 1.0) < 1e-9
    pr = metrics.precision_recall(torch.randn(500, 4), torch.randn(500, 4), device="cpu")
    assert 0.7 < pr[0] <= 1 and 0.7 < pr[1] <= 1


def test_profile_measurement_runs():
    gmm = random_mixture(d=5, seed=1)
    G, mu = moment_model(gmm)
    y0 = 999.0 * torch.randn(16, 5, generator=torch.Generator().manual_seed(0))
    prof = arex.measure_profile([(lambda y, s: gmm.denoise(y, s), y0, mu.expand(16, 5))], 999.0, G, steps=10)
    assert prof["phi"].shape == (10, 5) and torch.isfinite(prof["phi"]).all()
    sur = arex.Surrogate(G, prof)
    out = arex.sample(lambda y, s: gmm.denoise(y, s), y0, schedules.uniform_t(4, 1e-3), sur, "ab2", 0.2,
                      center=mu.expand(16, 5))
    assert torch.isfinite(out).all()


def test_optimize_schedule_factor():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import optimize_schedule as osch
    lam = torch.tensor([1e-3, 0.1, 1.0, 10.0])
    sig = schedules.edm(5)
    A = osch.factor(lam, "ddim", sig)
    m = torch.ones(4)
    for s1, s2 in zip(sig[:-1], sig[1:]):
        m = m * (lam + s1 * s2) / (lam + s1 ** 2)
    assert torch.allclose(A, m)


def test_convdct_and_jvp():
    from gcgg.convdct import ConvDCT
    from gcgg.sampling import make_jvp
    conv = ConvDCT(3)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 7, 6, generator=g)
    assert torch.allclose(conv.inverse(conv.forward(x)), x, atol=1e-12)
    yv = torch.randn(2, 3, 9, 5, 4, generator=g)
    assert abs(float((conv.forward(x) * yv).sum() - (x * conv.adjoint(yv)).sum())) < 1e-9
    G, mean, cov = random_gaussian(d=6, seed=3)
    c = mean.expand(4, 6)

    class Den:
        nfe = 0

        def __call__(self, y, s):
            self.nfe += 1
            return G.denoise(y, s, c)
    y = torch.randn(4, 6, generator=g)
    v = torch.randn(4, 6, generator=g)
    for mode, tol in (("autograd", 1e-10), ("fd", 1e-8)):
        den = Den()
        D, Jv = make_jvp(den, mode)(y, 0.7, v)
        assert torch.allclose(Jv, G.spectral(v, G.g(0.7)), atol=tol, rtol=tol), mode
        assert den.nfe == 2


class AttentionOp(torch.autograd.Function):
    """Stand-in for EDM's custom attention Function (no forward-mode rule)."""
    @staticmethod
    def forward(ctx, q, k):
        return torch.einsum("ncq,nck->nqk", q.to(torch.float32), (k / math.sqrt(q.shape[1])).to(torch.float32)).softmax(dim=2).to(q.dtype)

    @staticmethod
    def backward(ctx, dw):
        raise NotImplementedError


class _Blk(torch.nn.Module):
    def forward(self, x):
        w = AttentionOp.apply(x, x)
        return torch.einsum("nqk,nck->ncq", w, x)


def test_edm_jvp_context_patches_attention():
    from types import SimpleNamespace
    from gcgg.models.edm import EDMModel
    fake = SimpleNamespace(net=torch.nn.Sequential(_Blk()))
    x = torch.randn(2, 4, 5, dtype=torch.float32, generator=torch.Generator().manual_seed(0))
    v = torch.randn_like(x)
    with pytest.raises(RuntimeError):
        torch.func.jvp(fake.net, (x,), (v,))
    with EDMModel.jvp_context(fake):
        out, jv = torch.func.jvp(fake.net, (x,), (v,))
    assert globals()["AttentionOp"] is AttentionOp                     # restored
    assert torch.allclose(out, fake.net(x), atol=1e-6)
    eps = 1e-3
    fd = (fake.net(x + eps * v) - fake.net(x - eps * v)) / (2 * eps)
    assert torch.allclose(jv, fd, atol=1e-3)


def test_cas_stop_gradient_on_weak_terms():
    from gcgg.sampling import make_jvp
    model = ToyImageModel()
    G = gaussian.build(_stats(model), kind="full", cond=True, basis_dtype=torch.float64)
    lab = torch.tensor([0, 1, 1])
    c = make_centers(G, lab, 3, "class")
    g = torch.Generator().manual_seed(4)
    y, v = torch.randn(3, 48, generator=g), torch.randn(3, 48, generator=g)
    s, w = 1.5, 0.7
    Jc = torch.func.jvp(lambda yy: model.denoise(yy, s, lab), (y,), (v,))[1]
    Ju = torch.func.jvp(lambda yy: model.denoise(yy, s, lab, uncond=True), (y,), (v,))[1]
    for stop, want in ((True, (1 + w) * Jc), (False, (1 + w) * Jc - w * Ju)):
        den = Guided(model, lab, [Term("cfg", w)], G, c)
        den.stop_weak = stop
        D, Jv = make_jvp(den, "autograd", model)(y, s, v)
        assert torch.allclose(Jv, want, atol=1e-10), stop
        Dc, Du = model.denoise_cfg(y, s, lab)
        assert torch.allclose(D, Dc + w * (Dc - Du), atol=1e-12)
        assert den.nfe == 2


def test_group_norm_plain_and_context():
    from gcgg.models.base import _group_norm_plain, forward_ad_friendly
    g = torch.Generator().manual_seed(0)
    for dt in (torch.float32, torch.float64):
        x = torch.randn(3, 8, 5, 4, generator=g, dtype=dt)
        w, b = torch.randn(8, generator=g, dtype=dt), torch.randn(8, generator=g, dtype=dt)
        ref = torch.nn.functional.group_norm(x, 4, w, b, 1e-6)
        out = _group_norm_plain(x, 4, w, b, 1e-6)
        assert out.dtype == dt and torch.allclose(out, ref, atol=1e-5 if dt == torch.float32 else 1e-12)
        assert torch.allclose(_group_norm_plain(x, 2), torch.nn.functional.group_norm(x, 2), atol=1e-5)
    orig = torch.nn.functional.group_norm
    with forward_ad_friendly():
        assert torch.nn.functional.group_norm is _group_norm_plain
        gn = torch.nn.GroupNorm(2, 4).double()
        xx = torch.randn(2, 4, 3, 3, dtype=torch.float64, generator=g)
        vv = torch.randn(2, 3, 3, 4, dtype=torch.float64, generator=g).permute(0, 3, 1, 2)
        _, jv = torch.func.jvp(gn, (xx,), (vv,))
    assert torch.nn.functional.group_norm is orig
    eps = 1e-6
    fd = (gn(xx + eps * vv) - gn(xx - eps * vv)) / (2 * eps)
    assert torch.allclose(jv, fd, atol=1e-6)


def test_teleport_needs_an_s_max_grid():
    from gcgg.sampling import build_grid

    class Quad(DiffusionModel):
        default_grid = "quad"
        abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
    with pytest.raises(ValueError):
        build_grid(Quad(), Method(solver="dpmpp2m", nfe=5, teleport=5.0))
    sig = build_grid(Quad(), Method(solver="dpmpp2m", nfe=5, teleport=5.0, grid="edm"))
    assert abs(sig[0] - 5.0) < 1e-12


def test_traj_error_reference_and_gc_on_gaussian():
    """traj_error: the reference is the fine-grid base ODE; on a Gaussian target with the exact denoiser, GC is
    exact, so its error is at the reference's resolution while the base solver's is not."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import traj_error
    model = ToyImageModel()
    mu, cov = model.moments()
    gm = GaussianMixture([1.0], mu[None], cov[None])
    gm.shape, gm.name = model.shape, "toy-gauss"
    G = gaussian.build(gaussian.stats_from_moments(mu, cov, model.shape), kind="full", basis_dtype=torch.float64)
    base = Method(solver="dpmpp2m", nfe=5, gc=True, terms=[Term("gg", 0.1, 0.1, 0.7)])
    rm = traj_error.reference_method(base, "dpmpp3m", 200)
    assert rm.solver == "dpmpp3m" and rm.nfe == 200 and not rm.gc and rm.terms == base.terms
    seeds = list(range(16))
    ref = traj_error.endpoints(Sampler(gm, traj_error.reference_method(Method(nfe=5), "dpmpp3m", 200), G), seeds, 8)
    e = {}
    for gc in (False, True):
        y = traj_error.endpoints(Sampler(gm, Method(solver="dpmpp2m", nfe=5, gc=gc), G), seeds, 8)
        e[gc] = float((y - ref).pow(2).mean(1).sqrt().mean())
    assert e[True] < 1e-2 * e[False]


def test_fit_gaussian_from_latents(tmp_path):
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import fit_gaussian
    g = torch.Generator().manual_seed(0)
    K, per, shape = 3, 40, (2, 4, 4)
    labels = torch.arange(K * per) % K
    x = torch.randn(K * per, 32, generator=g) + labels[:, None].float()
    lat = str(tmp_path / "lat.pt")
    torch.save({"x": x, "labels": labels, "shape": shape, "num_classes": K}, lat)
    out = str(tmp_path / "st.pt")
    argv = sys.argv
    sys.argv = ["fit_gaussian.py", "--latents", lat, "--out", out, "--batch", "50"]
    try:
        fit_gaussian.main()
    finally:
        sys.argv = argv
    st = torch.load(out, weights_only=False)
    xd = x.to(torch.float64)
    assert torch.allclose(st["mean"], xd.mean(0), atol=1e-10)
    lam_ref = torch.linalg.eigvalsh(torch.cov(xd.T)).flip(0)
    assert torch.allclose(st["total"]["lam"], lam_ref, atol=1e-8)
    assert torch.allclose(st["class_means"][1].double(), xd[labels == 1].mean(0), atol=1e-6)
    G = gaussian.build(st, kind="full", cond=True)
    assert G.class_means.shape == (K, 32)
