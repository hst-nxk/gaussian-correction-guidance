"""SADrift (Li et al., NeurIPS 2026, "Inference-Time Self-Aligned Drift for Few-Step Flow Matching") on SiT-XL/2, run
through the authors' released sampler (third_party/SADrift @ 7cbda5e, src/sadrift; setup_third_party.sh) inside our
pipeline, so that it shares the seeds, labels, network precision, VAE and FID with every other method.

The released sampler is Heun on the uniform grid t = linspace(0, 1, nodes) with two paired-CFG evaluations per
interval (the terminal one included): NFE = 2 (nodes - 1), so only even budgets exist.  CFG follows SiT's
forward_with_cfg (the first three latent channels are guided), as in our SiT runs.  The sampler calls the network
itself, on the exact times 0 <= t <= 1 of its grid (our SiT wrapper clamps t to [1e-3, 1 - 1e-3] for the other
solvers, as AREX does; SADrift is run as released).  The network runs under the same autocast as our other SiT runs.
strength (authors' default 0.75; 0 = the raw Heun baseline of their code) is selected on held-out seeds like the
weights of the other baselines.  use_ou: the authors' optional calibrated OU variant (off by default, as released)."""
import contextlib
import os
import sys

import torch


def _import(third_party="third_party"):
    src = os.path.abspath(os.path.join(third_party, "SADrift", "src"))
    if not os.path.isdir(os.path.join(src, "sadrift")):
        raise FileNotFoundError(f"{src}/sadrift not found: run bash setup_third_party.sh")
    if src not in sys.path:
        sys.path.insert(0, src)
    from sadrift.sit import sample
    return sample


class SiTNet:
    """The raw SiT network as SADrift calls it: net(x (B, 4, 32, 32), t (B,), y (B,)) -> velocity (B, 4, 32, 32)."""
    training = False

    def __init__(self, model, timer=None):
        self.model = model
        self.patch_size = model.net.patch_size
        self.timer = timer

    def __call__(self, x, t, y):
        m = self.model
        ctx = self.timer("network") if self.timer is not None else contextlib.nullcontext()
        with ctx, torch.autocast("cuda", dtype=m.dtype, enabled=m.dtype is not None and m.device.type == "cuda"):
            o = m.net(x.to(torch.float32), t.to(torch.float32), y.long())
        m.rows += x.shape[0]
        return o.float()


def nodes_for_nfe(nfe):
    if nfe < 2 or nfe % 2:
        raise ValueError(f"SADrift uses 2 (nodes - 1) evaluations: NFE must be even and >= 2, not {nfe}")
    return nfe // 2 + 1


def cfg_scale(terms):
    """CFG scale of the method's guidance terms (1 without CFG); only full-range CFG on three channels."""
    cfg = [t for t in terms if t.kind == "cfg"]
    if len(cfg) != len(terms):
        raise ValueError("SADrift is run with CFG only (no other guidance terms)")
    if not cfg:
        return 1.0
    (t,) = cfg
    if (t.t_lo, t.t_hi) != (0.0, 1.0) or (t.channels or 0) != 3:
        raise ValueError("SADrift's released sampler applies CFG on every step to the first three channels")
    return 1.0 + float(t.w)


def sample(model, xi, labels, method, timer=None, third_party="third_party"):
    """xi: (B, 4096) standard normal noise of our seeds; returns (latents (B, 4096) float64, NFE)."""
    run = _import(third_party)
    B = xi.shape[0]
    z = xi.reshape(B, *model.shape).to(torch.float32)
    nodes = nodes_for_nfe(method.nfe)
    out = run(SiTNet(model, timer), z, labels.to(model.device).long(), nodes=nodes, cfg_scale=cfg_scale(method.terms),
              strength=float(method.sadrift_strength), use_ou=bool(method.sadrift_ou))
    if out.paired_cfg_nfe != 2 * (nodes - 1):
        raise RuntimeError(f"SADrift made {out.paired_cfg_nfe} evaluations, expected {2 * (nodes - 1)}")
    return out.latents.reshape(B, -1).to(torch.float64), out.paired_cfg_nfe
