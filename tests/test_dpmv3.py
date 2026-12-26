"""DPM-Solver-v3 (gcgg/dpmv3.py) runs the official sampler and statistics inside the pipeline.  The tests need
third_party/DPM-Solver-v3 with the statistics of EDM CIFAR-10 uncond-VP (bash setup_third_party.sh) and are skipped
otherwise.  Toy network: the exact denoiser of a Gaussian with independent pixels, so they run on the CPU in seconds."""
import os

import pytest
import torch

from gcgg import dpmv3, gaussian
from gcgg.models.base import DiffusionModel
from gcgg.sampling import Method, Sampler
from gcgg.utils import StackedRandomGenerator

TP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")
EMS = os.path.join(TP, "DPM-Solver-v3", "codebases", "edm", "statistics", "edm-cifar10-32x32-uncond-vp")
need = pytest.mark.skipif(not os.path.isdir(os.path.join(EMS, "0.002_80.0_1200_1024")),
                          reason="third_party/DPM-Solver-v3 or its statistics missing (bash setup_third_party.sh)")
SEEDS = [3, 7]
D = 3 * 32 * 32


@pytest.fixture(autouse=True)
def tables_on_the_cpu(monkeypatch):
    """The official class moves its tables to the GPU; without a GPU they stay where they are."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)


class Toy(DiffusionModel):
    """The exact denoiser of N(mean, diag(lam)) with the name, shape and noise range of the EDM network."""
    name = "edm-cifar10-uncond-vp"
    shape = (3, 32, 32)
    prior = "ve"
    default_grid = "edm"
    grid_defaults = {"s_min": 0.002, "s_max": 80.0, "rho": 7.0}
    num_classes = 0

    def __init__(self):
        super().__init__("cuda" if torch.cuda.is_available() else "cpu")
        self.third_party = TP
        self.mean = torch.linspace(-0.3, 0.3, D, dtype=torch.float64, device=self.device)
        self.lam = torch.logspace(-4, 0, D, dtype=torch.float64, device=self.device)

    def denoise(self, y, s, labels=None, uncond=False):
        self.rows += y.shape[0]
        return self.mean + self.lam / (self.lam + float(s) ** 2) * (y - self.mean)


def gauss(model):
    return gaussian.from_moments(model.mean.cpu(), torch.diag(model.lam.cpu()), model.shape, kind="diag",
                                 basis_dtype=torch.float64, device=model.device)


@need
@pytest.mark.parametrize("nfe", [4, 5, 6, 8, 10, 15])
def test_pipeline_equals_direct_call_of_the_official_sampler(nfe):
    model = Toy()
    y, _, n = Sampler(model, Method(solver="dpmv3", nfe=nfe)).sample(SEEDS)
    assert n == nfe
    V3, Schedule, root = dpmv3._import(TP)
    solver = V3(dpmv3.ems_dir(model.name, nfe, root), Schedule(), steps=nfe, t_start=80.0, t_end=0.002,
                skip_type="logSNR", device=str(model.device))
    z = StackedRandomGenerator(model.device, SEEDS).randn([2, *model.shape], device=model.device)

    def eps(x, t):
        s = float(t.reshape(-1)[0])
        return (x - model.denoise(x.reshape(2, -1), s).reshape(x.shape)) / s
    ref = solver.sample(eps, z.to(torch.float64) * 80.0, order=3, p_pseudo=nfe <= 5, use_corrector=nfe <= 6,
                        c_pseudo=False, lower_order_final=True)
    assert torch.allclose(y, ref.reshape(2, -1), rtol=1e-6, atol=1e-6), float((y - ref.reshape(2, -1)).abs().max())


@need
@pytest.mark.parametrize("nfe", [5, 6, 10])
@pytest.mark.parametrize("level", [40.0, 10.0, 2.0])
def test_teleportation_starts_at_the_tabulated_level_next_to_the_selected_one(nfe, level):
    model = Toy()
    G = gauss(model)
    s = Sampler(model, Method(solver="dpmv3", nfe=nfe, teleport=level), G)
    table = s.v3.statistics_steps                          # levels exp(-lambda), uniform between 80 and 0.002
    half = 0.5 * torch.log(torch.tensor(80.0 / 0.002)).item() / table
    assert len(s.sig) == nfe + 1 and abs(torch.log(torch.tensor(s.sig[0] / level)).item()) <= half * 1.001
    assert s.sig[-1] == pytest.approx(0.002, rel=1e-5) and all(a > b for a, b in zip(s.sig, s.sig[1:]))
    ref = Sampler(model, Method(solver="dpmv3", nfe=nfe)).v3
    assert torch.equal(s.v3.L, ref.L) and torch.equal(s.v3.ts, ref.ts)         # the statistics keep their levels
    xi = StackedRandomGenerator(model.device, SEEDS).randn([2, D], device=model.device).to(torch.float64)
    c = model.mean.expand(2, D)
    assert torch.allclose(s.initial(xi, c), G.flow(80.0 * xi, 80.0, s.sig[0], c), rtol=1e-12, atol=1e-12)


@need
def test_teleported_sampler_converges_to_the_exact_solution():
    model = Toy()
    G = gauss(model)
    xi = StackedRandomGenerator(model.device, SEEDS).randn([2, *model.shape], device=model.device).to(torch.float64)
    exact = G.flow(80.0 * xi.reshape(2, D), 80.0, 0.002, model.mean.expand(2, D))
    err = []
    for nfe in (10, 40):
        y, _, n = Sampler(model, Method(solver="dpmv3", nfe=nfe, teleport=10.0), G).sample(SEEDS)
        assert n == nfe
        err.append(float((y - exact).pow(2).mean().sqrt()))
    # from 10 steps on, the official tables have 120 levels, whose trapezoidal rule leaves an error of about 2e-3
    assert err[1] < 0.3 * err[0] and err[1] < 5e-3, err


@need
def test_refuses_what_the_official_sampler_does_not_do():
    model = Toy()
    for bad in (dict(gc=True), dict(grid="edm"), dict(prior="gauss")):
        with pytest.raises(ValueError):
            Sampler(model, Method(solver="dpmv3", nfe=5, **bad), gauss(model))
    model.name = "edm-cifar10-cond-vp"
    with pytest.raises(FileNotFoundError):
        Sampler(model, Method(solver="dpmv3", nfe=5))
