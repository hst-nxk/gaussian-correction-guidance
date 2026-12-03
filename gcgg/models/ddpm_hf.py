"""google/ddpm-cifar10-32 (Ho et al., 2020) through diffusers: discrete-time noise prediction with the linear beta
schedule 1e-4 ... 0.02 over 1000 steps.  This is the model of the paper's CIFAR-10 pilot (Sec. 6).

D(y, s) = y - s eps(sqrt(abar) y, tau) with abar = 1 / (1 + s^2).  On the table's noise levels tau is the integer
time step; elsewhere (AREX nodes, teleportation) tau is interpolated linearly in log s and passed as a float."""
import math

import numpy as np
import torch

from .base import DiffusionModel


def ddpm_abar(T=1000, beta_start=1e-4, beta_end=0.02):
    return torch.cumprod(1 - torch.linspace(beta_start, beta_end, T, dtype=torch.float64), 0)


class DDPMCifarModel(DiffusionModel):
    shape = (3, 32, 32)
    num_classes = 0
    prior = "vp"
    default_grid = "quad"

    def __init__(self, path="google/ddpm-cifar10-32", device="cuda", precision="fp16"):
        super().__init__(device)
        from diffusers import UNet2DModel
        self.unet = UNet2DModel.from_pretrained(path).to(self.device).eval().requires_grad_(False)
        self.abar = ddpm_abar()
        self.s_table = torch.sqrt((1 - self.abar) / self.abar)
        self.s_np = self.s_table.numpy().copy()           # numpy copies: tau_of also runs inside torch.func.jvp (CAS)
        self.log_s = np.log(self.s_np)
        self.name = "ddpm-cifar10-32"
        self.grid_defaults = {"s_min": float(self.s_table[0]), "s_max": float(self.s_table[-1]), "rho": 7.0}
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[precision]

    def tau_of(self, s):
        i = int(np.argmin(np.abs(self.s_np - s)))
        if abs(float(self.s_np[i]) - s) <= 1e-9 * max(s, 1e-12):
            return float(i)
        return float(np.interp(math.log(s), self.log_s, np.arange(len(self.log_s), dtype=np.float64)))

    @torch.no_grad()
    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        if uncond or perturb:
            raise ValueError("the DDPM model supports neither CFG nor PAG")
        B = y.shape[0]
        s = float(s)
        tau = self.tau_of(s)
        a = 1.0 / (1.0 + s * s)
        x = (math.sqrt(a) * y).reshape(B, *self.shape).to(torch.float32)
        tt = torch.full((B,), tau, device=self.device)
        tt = tt.long() if tau == int(tau) else tt
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None and self.device.type == "cuda"):
            eps = self.unet(x, tt).sample
        self.rows += B
        return y - s * eps.float().reshape(B, -1).to(y.dtype)

    def decode(self, y):
        return self.to_uint8(y.reshape(-1, *self.shape))
