"""SiT-XL/2 (Ma et al., 2024) on ImageNet-256 latents of the Stable Diffusion VAE (d = 4 x 32 x 32 = 4096).

Velocity model with x_t = (1 - t) x0 + t x1, t = 1 is data (SiT's Linear path).  CFG follows SiT's
forward_with_cfg: one double-batch forward with the null label 1000; by default only the first three latent
channels are guided (cfg_channels = 3, the DiT / SiT convention reproduced by AREX), see guidance.py.
Network precision: bf16 autocast by default (the AREX protocol), fp32 or fp16 on request.
"""
import os
import sys
import types

import torch

from .base import FlowModel

SIT_URL = ("https://www.dl.dropboxusercontent.com/scl/fi/as9oeomcbub47de5g4be0/SiT-XL-2-256.pt"
           "?rlkey=uxzxmpicu46coq3msb17b9ofa&dl=0")
LATENT_SCALE = 0.18215
NULL_LABEL = 1000


def _attention_identity_forward(self, x, *args, **kwargs):
    """timm Attention with the attention matrix replaced by the identity: the output is proj(values)."""
    B, N, C = x.shape
    v = self.qkv(x)[..., 2 * C:]                             # (B, N, heads * head_dim), timm's layout
    if hasattr(self, "norm"):
        v = self.norm(v)
    x = self.proj(v)
    return self.proj_drop(x) if hasattr(self, "proj_drop") else x


class SiTModel(FlowModel):
    shape = (4, 32, 32)
    num_classes = 1000
    supports_cfg = True
    supports_pag = True

    def __init__(self, ckpt, repo_dir, device="cuda", vae="mse", vae_path=None, precision="bf16",
                 pag_layers=(13,), name="sit-xl2-256"):
        super().__init__(device)
        repo_dir = os.path.abspath(repo_dir)
        self.third_party = os.path.dirname(repo_dir)          # SADrift's released sampler lives next to SiT
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from models import SiT_models                        # SiT repository (third_party/SiT)
        self.name = name
        self.net = SiT_models["SiT-XL/2"](input_size=32, num_classes=1000).to(self.device).eval()
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net.load_state_dict(sd.get("ema", sd) if isinstance(sd, dict) else sd)
        self.net.requires_grad_(False)
        from diffusers.models import AutoencoderKL
        src = vae_path if vae_path else f"stabilityai/sd-vae-ft-{vae}"
        self.vae = AutoencoderKL.from_pretrained(src).to(self.device).eval().requires_grad_(False)
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[precision]
        self.pag_layers = tuple(int(i) for i in pag_layers)

    def _forward(self, x, t, labels, perturb=False):
        B = x.shape[0]
        tt = torch.full((B,), self.tc(t), device=self.device, dtype=torch.float32)
        if perturb:
            for i in self.pag_layers:
                a = self.net.blocks[i].attn
                a.forward = types.MethodType(_attention_identity_forward, a)
        try:
            with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None and self.device.type == "cuda"):
                o = self.net(x.reshape(B, *self.shape).to(torch.float32), tt, labels.to(self.device).long())
        finally:
            if perturb:
                for i in self.pag_layers:
                    self.net.blocks[i].attn.__dict__.pop("forward", None)
        self.rows += B
        return o.float().reshape(B, -1)

    @torch.no_grad()
    def velocity(self, x, t, labels=None, uncond=False, perturb=False):
        lab = torch.full((x.shape[0],), NULL_LABEL, device=self.device) if uncond else labels
        return self._forward(x, t, lab, perturb=perturb).to(torch.float64)

    @torch.no_grad()
    def denoise_cfg(self, y, s, labels):
        """(D_cond, D_uncond) from one double-batch forward (SiT's forward_with_cfg)."""
        t = 1.0 / (1.0 + float(s))
        x = t * y
        B = x.shape[0]
        lab = torch.cat([labels.to(self.device).long(), torch.full((B,), NULL_LABEL, device=self.device)])
        o = self._forward(torch.cat([x, x]), t, lab).to(torch.float64)
        vc, vu = o[:B], o[B:]
        return x + (1 - t) * vc, x + (1 - t) * vu

    @torch.no_grad()
    def decode(self, y, chunk=16):
        """Latents -> uint8 images, `chunk` at a time: every image is decoded on its own (group norm, no batch
        statistics), so the chunk only bounds the decoder's activation memory (about 0.2 GB per image at 256 x 256)."""
        out = []
        for z in y.split(chunk):
            with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None and self.device.type == "cuda"):
                img = self.vae.decode(z.reshape(-1, *self.shape).to(torch.float32) / LATENT_SCALE).sample
            out.append(self.to_uint8(img.float()))
        return torch.cat(out)

    @torch.no_grad()
    def encode(self, img_u8, generator=None, chunk=32):
        """uint8 images (B, 3, 256, 256) -> scaled latents (B, 4096) (a sample of the posterior, as in training),
        `chunk` images at a time (see VAEOnly.encode)."""
        out = []
        for i in range(0, img_u8.shape[0], chunk):
            x = img_u8[i:i + chunk].to(self.device, torch.float32) / 127.5 - 1
            dist = self.vae.encode(x).latent_dist
            out.append((dist.sample(generator=generator) * LATENT_SCALE).reshape(x.shape[0], -1))
        return torch.cat(out)


class VAEOnly:
    """The SD VAE without the SiT network (fit_gaussian.py encodes the training set with it)."""

    def __init__(self, device="cuda", vae="mse", vae_path=None):
        from diffusers.models import AutoencoderKL
        self.device = torch.device(device)
        src = vae_path if vae_path else f"stabilityai/sd-vae-ft-{vae}"
        self.vae = AutoencoderKL.from_pretrained(src).to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, img_u8, generator=None, chunk=32):
        """Latents of uint8 images, encoded `chunk` images at a time (the encoder's activations at 256 x 256 take
        about 35 MB per image, so a whole fitting batch with its flips would not fit on a 24 GB GPU)."""
        out = []
        for i in range(0, img_u8.shape[0], chunk):
            x = img_u8[i:i + chunk].to(self.device, torch.float32) / 127.5 - 1
            dist = self.vae.encode(x).latent_dist
            out.append((dist.sample(generator=generator) * LATENT_SCALE).reshape(x.shape[0], -1))
        return torch.cat(out)
