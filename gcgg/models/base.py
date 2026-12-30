"""Common interface of the pretrained models.

Every model is used through its denoiser in the variance-exploding coordinates of the package,

    D(y, s, labels) ~ E[x | x + s eps = y],   y, D: (B, d) float64,

whatever its native parameterisation (EDM preconditioned denoisers, flow-matching velocities, DDPM noise
predictions).  Conversions:
    flow matching   x_t = t y, t = 1 / (1 + s);  D = x_t + (1 - t) v(x_t, t)
    VP / DDPM       x_tau = sqrt(abar) y, s^2 = (1 - abar) / abar;  D = y - s eps(x_tau, tau)

Attributes used by the samplers:
    shape           (C, H, W) of the diffusion space (latents for SiT)
    num_classes     0 for unconditional models
    prior           how the initial state is drawn from N(0, I) noise xi at s_0:
                      've'  y0 = s0 xi            (EDM convention)
                      'fm'  y0 = (1 + s0) xi      (x_{t0} = xi, flow-matching convention)
                      'vp'  y0 = sqrt(1 + s0^2) xi (x_T = xi, DDPM convention)
    default_grid    grid spec of schedules.make and its defaults (s_min, s_max, rho, t_min)
    timesteps       {noise level: network timestep} set by the sampler for models whose released pipeline rounds its
                    timesteps (integer_timesteps = True: SANA); None: the model's own map
    rows            number of per-sample network forward passes so far (a CFG double batch counts twice)
"""
import contextlib
import math

import torch


def sdpa_math():
    """Route F.scaled_dot_product_attention to its math kernel: the fused kernels have no forward-mode AD rule."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel([SDPBackend.MATH])
    except ImportError:                                    # torch < 2.3
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)


def _group_norm_plain(input, num_groups, weight=None, bias=None, eps=1e-5):
    """F.group_norm from reshapes and reductions (in float32 or wider).  The forward-mode AD rule of the fused
    kernel fails on some memory layouts ('view size is not compatible ...'); this version works on any layout.
    Output dtype as F.group_norm: float32 under CUDA autocast, the input dtype otherwise."""
    dt = torch.promote_types(input.dtype, torch.float32)
    x = input.to(dt)
    B, C = x.shape[0], x.shape[1]
    xg = x.reshape(B, num_groups, -1)
    mean = xg.mean(-1, keepdim=True)
    var = (xg - mean).square().mean(-1, keepdim=True)
    out = ((xg - mean) * torch.rsqrt(var + eps)).reshape(x.shape)
    shape = (1, C) + (1,) * (x.dim() - 2)
    if weight is not None:
        out = out * weight.to(dt).reshape(shape)
    if bias is not None:
        out = out + bias.to(dt).reshape(shape)
    autocast = input.is_cuda and torch.is_autocast_enabled()
    return out if autocast else out.to(input.dtype)


@contextlib.contextmanager
def forward_ad_friendly():
    """Context for torch.func.jvp through a network: plain group normalisation and the SDPA math kernel."""
    orig = torch.nn.functional.group_norm
    torch.nn.functional.group_norm = _group_norm_plain
    try:
        with sdpa_math():
            yield
    finally:
        torch.nn.functional.group_norm = orig


class DiffusionModel:
    name = "base"
    shape = (3, 32, 32)
    num_classes = 0
    prior = "ve"
    default_grid = "edm"
    grid_defaults = {"s_min": 0.002, "s_max": 80.0, "rho": 7.0}
    supports_cfg = False
    supports_pag = False
    integer_timesteps = False
    timesteps = None

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.rows = 0

    @property
    def d(self):
        return int(math.prod(self.shape))

    # ---- to implement ----
    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        """(B, d) float64 -> (B, d) float64.  uncond: drop the labels (CFG); perturb: perturbed attention (PAG)."""
        raise NotImplementedError

    def decode(self, y):
        """Final states (B, d) -> uint8 images (B, 3, H, W)."""
        raise NotImplementedError

    # ---- provided ----
    def jvp_context(self):
        """Context in which torch.func.jvp runs through the network (covariance-aware sampling)."""
        return forward_ad_friendly()

    def noise(self, seeds, rnd):
        """N(0, I) noise (B, *shape) of the samples `seeds`: one generator per sample (rnd, a StackedRandomGenerator).
        SANA overrides this with the noise of the official AREX scripts."""
        return rnd.randn([len(seeds), *self.shape], device=self.device)

    def denoise_cfg(self, y, s, labels):
        """(D_cond, D_uncond).  Models with CFG support override this with one double-batch forward."""
        return self.denoise(y, s, labels), self.denoise(y, s, labels, uncond=True)

    def prior_scale(self, s0):
        if self.prior == "ve":
            return float(s0)
        if self.prior == "fm":
            return 1.0 + float(s0)
        if self.prior == "vp":
            return math.sqrt(1.0 + float(s0) ** 2)
        raise ValueError(self.prior)

    def one_hot(self, labels):
        return torch.nn.functional.one_hot(labels.long(), self.num_classes).to(torch.float32)

    @staticmethod
    def to_uint8(x):
        """[-1, 1] images -> uint8 with the EDM / DiT rounding (x * 127.5 + 128, clipped, truncated)."""
        return (x.to(torch.float32) * 127.5 + 128).clip(0, 255).to(torch.uint8)


class FlowModel(DiffusionModel):
    """Base for velocity models with x_t = (1 - t) x0 + t x1 (t = 1 is data): subclasses implement velocity()."""
    prior = "fm"
    default_grid = "uniform_t"
    grid_defaults = {"t_min": 1e-3, "s_min": 1e-3, "s_max": 999.0, "rho": 7.0}
    t_clamp = (1e-3, 1 - 1e-3)       # network time range used by AREX for SiT and TorchCFM

    def velocity(self, x, t, labels=None, uncond=False, perturb=False):
        raise NotImplementedError

    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        t = 1.0 / (1.0 + float(s))
        x = t * y
        v = self.velocity(x, t, labels, uncond=uncond, perturb=perturb).to(y.dtype)
        return x + (1.0 - t) * v

    def tc(self, t):
        return min(max(float(t), self.t_clamp[0]), self.t_clamp[1])
