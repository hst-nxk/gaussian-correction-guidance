"""SADrift (gcgg/sadrift.py) runs the authors' released sampler inside our pipeline.  The tests that call it need
third_party/SADrift (bash setup_third_party.sh) and are skipped otherwise."""
import os

import pytest
import torch

from gcgg import cli, sadrift
from gcgg.guidance import Term
from gcgg.models.base import FlowModel
from gcgg.sampling import Method, Sampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TP = os.path.join(ROOT, "third_party")
HAVE = os.path.isdir(os.path.join(TP, "SADrift", "src", "sadrift"))
need = pytest.mark.skipif(not HAVE, reason="third_party/SADrift missing (bash setup_third_party.sh)")


@pytest.fixture(autouse=True)
def float32_default():
    """conftest.py makes float64 the default for the exactness tests; SADrift and SiT run in float32 (the default of
    sample.py), so these tests do too."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(old)


class TinyNet(torch.nn.Module):
    """A smooth, label- and time-dependent velocity field with SiT's call signature (4 latent channels)."""
    patch_size = 2

    def __init__(self, classes=1000):                    # + SiT's null label 1000, which SADrift hard-codes
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.A = torch.nn.Parameter(0.3 * torch.randn(4, 4, generator=g, dtype=torch.float32))
        self.emb = torch.nn.Parameter(torch.randn(classes + 1, 4, generator=g, dtype=torch.float32))

    def forward(self, x, t, y):
        h = torch.einsum("ij,bjhw->bihw", self.A, x) * (1 + t)[:, None, None, None]
        return torch.tanh(h) + self.emb[y][:, :, None, None] * (1 - t)[:, None, None, None] - x


class FakeSiT(FlowModel):
    name = "sit-fake"
    shape = (4, 8, 8)
    num_classes = 10
    supports_cfg = True

    def __init__(self):
        super().__init__("cpu")
        self.net = TinyNet().eval()
        self.dtype = None
        self.third_party = TP


def method(nfe, cfg=1.5, strength=0.75, **kw):
    terms = [Term("cfg", cfg - 1.0, channels=3)] if cfg != 1.0 else []
    return Method(solver="sadrift", nfe=nfe, sadrift_strength=strength, terms=terms, **kw)


def test_nodes_and_cfg_scale():
    assert sadrift.nodes_for_nfe(8) == 5 and sadrift.nodes_for_nfe(10) == 6 and sadrift.nodes_for_nfe(4) == 3
    for bad in (5, 1, 0):
        with pytest.raises(ValueError):
            sadrift.nodes_for_nfe(bad)
    assert sadrift.cfg_scale([]) == 1.0
    assert sadrift.cfg_scale([Term("cfg", 0.5, channels=3)]) == 1.5
    with pytest.raises(ValueError):
        sadrift.cfg_scale([Term("cfg", 0.5, 0.2, 0.8, channels=3)])      # CFG on an interval: not as released
    with pytest.raises(ValueError):
        sadrift.cfg_scale([Term("cfg", 0.5)])                            # all four channels
    with pytest.raises(ValueError):
        sadrift.cfg_scale([Term("cfg", 0.5, channels=3), Term("gg", 0.1)])


def test_method_tag_and_cli():
    import argparse
    assert method(10).tag() == "sadrift-s0.75+cfg0.5_nfe10"
    assert method(8, cfg=1.0, strength=0.0).tag() == "sadrift-s0_nfe8"
    p = argparse.ArgumentParser()
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p, nfe_required=False)
    a = p.parse_args(["--model", "sit-xl2-256", "--solver", "sadrift", "--nfe", "6", "--cfg", "1.5",
                      "--sadrift-strength", "0.5"])
    m = cli.method_from_args(a)
    assert (m.solver, m.nfe, m.sadrift_strength, m.sadrift_ou) == ("sadrift", 6, 0.5, False)
    assert sadrift.cfg_scale(m.terms) == 1.5
    cli.set_option(a, "sadrift_strength", 0.25)                  # held-out selection of the strength
    assert cli.method_from_args(a).sadrift_strength == 0.25


def test_sampler_refuses_what_sadrift_does_not_do():
    with pytest.raises(ValueError):
        Sampler(FakeSiT(), method(10, gc=True))
    with pytest.raises(ValueError):
        Sampler(FakeSiT(), method(10, teleport=5.0))


@need
def test_pipeline_equals_direct_call_of_the_released_sampler():
    """Our pipeline passes the same noise, labels, CFG scale and strength as a direct call of sadrift.sit.sample."""
    from gcgg.utils import StackedRandomGenerator
    model = FakeSiT()
    seeds = [3, 7, 11]
    for nfe, cfg, strength in ((8, 1.5, 0.75), (4, 1.5, 0.5), (6, 1.0, 0.75)):
        model.rows = 0
        y, labels, n = Sampler(model, method(nfe, cfg, strength)).sample(seeds)
        assert n == nfe and model.rows == 2 * len(seeds) * nfe
        rnd = StackedRandomGenerator(model.device, seeds)
        xi = rnd.randn([len(seeds), *model.shape], device=model.device).to(torch.float64)
        from sadrift.sit import sample as direct
        out = direct(model.net, xi.to(torch.float32), torch.as_tensor(seeds) % 10, nodes=nfe // 2 + 1,
                     cfg_scale=cfg, strength=strength)
        assert torch.equal(labels, torch.as_tensor(seeds) % 10)
        assert torch.equal(y, out.latents.reshape(len(seeds), -1).to(torch.float64))


@need
def test_strength_zero_is_heun_on_the_uniform_grid_with_three_channel_cfg():
    model = FakeSiT()
    seeds = [0, 1]
    y, labels, n = Sampler(model, method(8, 1.5, 0.0)).sample(seeds)
    from gcgg.utils import StackedRandomGenerator
    x = StackedRandomGenerator(model.device, seeds).randn([2, *model.shape], device=model.device).to(torch.float32)

    def v(t, x):
        tt = torch.full((4,), t)
        o = model.net(torch.cat([x, x]), tt, torch.cat([labels, torch.full_like(labels, 1000)]))
        c, u = o[:2], o[2:]
        g = c.clone()
        g[:, :3] = u[:, :3] + 1.5 * (c[:, :3] - u[:, :3])
        return g
    ts = torch.linspace(0, 1, 5)
    for a, b in zip(ts[:-1], ts[1:]):
        h = float(b - a)
        k1 = v(float(a), x)
        k2 = v(float(a) + h, x + h * k1)
        x = x + h * (0.5 * k1 + 0.5 * k2)
    assert n == 8
    assert torch.allclose(y, x.reshape(2, -1).to(torch.float64), atol=1e-5)


@need
def test_default_strength_changes_the_samples():
    model = FakeSiT()
    y0, _, _ = Sampler(model, method(8, 1.5, 0.0)).sample([0, 1])
    y1, _, _ = Sampler(model, method(8, 1.5, 0.75)).sample([0, 1])
    assert torch.isfinite(y1).all() and (y1 - y0).abs().max() > 1e-4
