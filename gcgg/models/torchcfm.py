"""TorchCFM CIFAR-10 models (Tong et al., 2024): I-CFM, OT-CFM and FM checkpoints of the conditional-flow-matching
repository (examples/images/cifar10), loaded as in the official AREX code.  Velocity v(t, x) with
x_t = (1 - t) x0 + t x1 (t = 1 is data), images in [-1, 1]."""
import os
import sys
import types

import torch

from .base import FlowModel

CFM_URL = "https://github.com/atong01/conditional-flow-matching/releases/download/1.0.4/"


class TorchCFMModel(FlowModel):
    shape = (3, 32, 32)
    num_classes = 0

    def __init__(self, ckpt, repo_dir, device="cuda", name=None):
        super().__init__(device)
        repo_dir = os.path.abspath(repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        try:
            import ot  # noqa: F401  (POT, imported by torchcfm/__init__.py; not needed for sampling)
        except ImportError:
            sys.modules["ot"] = types.ModuleType("ot")
        from torchcfm.models.unet.unet import UNetModelWrapper
        self.net = UNetModelWrapper(dim=(3, 32, 32), num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2],
                                    num_heads=4, num_head_channels=64, attention_resolutions="16", dropout=0.1)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = ck["ema_model"] if "ema_model" in ck else ck
        sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
        self.net.load_state_dict(sd)
        self.net.to(self.device).eval().requires_grad_(False)
        self.name = name or os.path.basename(ckpt)

    @torch.no_grad()
    def velocity(self, x, t, labels=None, uncond=False, perturb=False):
        if uncond or perturb:
            raise ValueError("TorchCFM models support neither CFG nor PAG")
        B = x.shape[0]
        tt = torch.full((B,), self.tc(t), device=self.device, dtype=torch.float32)
        v = self.net(tt, x.reshape(B, *self.shape).to(torch.float32))
        self.rows += B
        return v.reshape(B, -1).to(torch.float64)

    def decode(self, y):
        return self.to_uint8(y.reshape(-1, *self.shape))
