"""EDM (Karras et al., 2022) and EDM2 (Karras et al., 2024) pickles.

The pickles embed their network code through torch_utils.persistence, so loading needs the `dnnlib` and
`torch_utils` packages of the matching repository on sys.path (third_party/edm for EDM, third_party/edm2 for EDM2;
see setup_third_party.sh).  The two repositories use the same package names, so a process loads one family only.

Both preconditioned networks take the variance-exploding state directly: D = net(y, sigma, class_labels).
"""
import contextlib
import math
import os
import pickle
import sys
import types

import torch

from .base import DiffusionModel, forward_ad_friendly

EDM_URL = "https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/"
EDM2_URL = "https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions/"

_FAMILY = {}


def _use_repo(repo_dir, family):
    if _FAMILY.get("loaded") not in (None, family):
        raise RuntimeError(f"a {_FAMILY['loaded']} pickle is already loaded in this process; EDM and EDM2 pickles "
                           "need different torch_utils packages and cannot be mixed")
    repo_dir = os.path.abspath(repo_dir)
    if not os.path.isdir(os.path.join(repo_dir, "torch_utils")):
        raise FileNotFoundError(f"{repo_dir} does not look like the {family} repository (run setup_third_party.sh)")
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    _FAMILY["loaded"] = family


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class EDMModel(DiffusionModel):
    """EDM checkpoints, e.g. edm-cifar10-32x32-uncond-vp.pkl.  Noise range [max(0.002, net.sigma_min),
    min(80, net.sigma_max)] as in EDM's sampler."""
    prior = "ve"
    default_grid = "edm"

    def __init__(self, pkl, repo_dir, device="cuda", name=None):
        super().__init__(device)
        _use_repo(repo_dir, "edm")
        self.third_party = os.path.dirname(repo_dir)          # DPM-Solver-v3 (gcgg/dpmv3.py) lives next to EDM
        self.net = _load_pickle(pkl)["ema"].to(self.device).eval().requires_grad_(False)
        self.name = name or os.path.basename(pkl)
        self.shape = (self.net.img_channels, self.net.img_resolution, self.net.img_resolution)
        self.num_classes = int(self.net.label_dim)
        s_min = max(0.002, float(getattr(self.net, "sigma_min", 0.002)))
        s_max = min(80.0, float(getattr(self.net, "sigma_max", 80.0)))
        self.grid_defaults = {"s_min": s_min, "s_max": s_max, "rho": 7.0}

    @contextlib.contextmanager
    def jvp_context(self):
        """EDM's AttentionOp is a custom autograd.Function without a forward-mode rule.  Inside this context the
        pickled modules compute the same attention weights with plain operations (identical values)."""
        saved = []
        for mod in self.net.modules():
            g = getattr(type(mod).forward, "__globals__", None)
            if g is not None and "AttentionOp" in g and all(g is not h for h, _ in saved):
                saved.append((g, g["AttentionOp"]))
                g["AttentionOp"] = _AttentionOpPlain
        try:
            with forward_ad_friendly():
                yield
        finally:
            for g, op in saved:
                g["AttentionOp"] = op

    @torch.no_grad()
    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        if uncond or perturb:
            raise ValueError("EDM checkpoints support neither CFG nor PAG")
        B = y.shape[0]
        x = y.reshape(B, *self.shape)
        sigma = torch.full((B,), float(s), device=self.device, dtype=torch.float64)
        cl = self.one_hot(labels).to(self.device) if self.num_classes else None
        D = self.net(x, sigma, cl)
        self.rows += B
        return D.reshape(B, -1).to(torch.float64)

    def decode(self, y):
        return self.to_uint8(y.reshape(-1, *self.shape))


class _AttentionOpPlain:
    """The forward of EDM's AttentionOp (training/networks.py) with differentiable plain operations."""
    @staticmethod
    def apply(q, k):
        return torch.einsum("ncq,nck->nqk", q.to(torch.float32),
                            (k / math.sqrt(q.shape[1])).to(torch.float32)).softmax(dim=2).to(q.dtype)


def _edm2_block_forward_identity_attention(self, x, emb):
    """EDM2 Block.forward with the attention matrix replaced by the identity (perturbed-attention guidance).
    Identical to training/networks_edm2.py otherwise; uses the helpers of the pickle's own module."""
    g = type(self).forward.__globals__
    resample, normalize, mp_silu, mp_sum = g["resample"], g["normalize"], g["mp_silu"], g["mp_sum"]
    x = resample(x, f=self.resample_filter, mode=self.resample_mode)
    if self.flavor == "enc":
        if self.conv_skip is not None:
            x = self.conv_skip(x)
        x = normalize(x, dim=1)
    y = self.conv_res0(mp_silu(x))
    c = self.emb_linear(emb, gain=self.emb_gain) + 1
    y = mp_silu(y * c.unsqueeze(2).unsqueeze(3).to(y.dtype))
    y = self.conv_res1(y)
    if self.flavor == "dec" and self.conv_skip is not None:
        x = self.conv_skip(x)
    x = mp_sum(x, y, t=self.res_balance)
    if self.num_heads != 0:
        y = self.attn_qkv(x)
        y = y.reshape(y.shape[0], self.num_heads, -1, 3, y.shape[2] * y.shape[3])
        q, k, v = normalize(y, dim=2).unbind(3)
        y = self.attn_proj(v.reshape(*x.shape))               # softmax(q k^T) -> identity: output = values
        x = mp_sum(x, y, t=self.attn_balance)
    if self.clip_act is not None:
        x = x.clip_(-self.clip_act, self.clip_act)
    return x


class EDM2Model(DiffusionModel):
    """EDM2 checkpoints (post-hoc EMA reconstructions), e.g. edm2-img64-s-1073741-0.075.pkl.  Pixel models use
    the StandardRGBEncoder ([-1, 1] range).  PAG perturbs the attention blocks whose names contain one of
    `pag_blocks` (default: the 8x8 blocks of the encoder and decoder)."""
    prior = "ve"
    default_grid = "edm"
    grid_defaults = {"s_min": 0.002, "s_max": 80.0, "rho": 7.0}
    supports_pag = True

    def __init__(self, pkl, repo_dir, device="cuda", name=None, pag_blocks=("8x8",)):
        super().__init__(device)
        _use_repo(repo_dir, "edm2")
        data = _load_pickle(pkl)
        self.net = data["ema"].to(self.device).eval().requires_grad_(False)
        self.encoder = data.get("encoder", None)
        if self.encoder is not None and hasattr(self.encoder, "init"):
            self.encoder.init(self.device)
        self.name = name or os.path.basename(pkl)
        self.shape = (self.net.img_channels, self.net.img_resolution, self.net.img_resolution)
        self.num_classes = int(self.net.label_dim)
        self._pag_blocks = []
        for bname, block in list(self.net.unet.enc.items()) + list(self.net.unet.dec.items()):
            if getattr(block, "num_heads", 0) and any(p in bname for p in pag_blocks):
                self._pag_blocks.append(block)

    @torch.no_grad()
    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        if uncond:
            raise ValueError("EDM2 ImageNet-64 checkpoints are class-conditional only (no CFG)")
        B = y.shape[0]
        x = y.reshape(B, *self.shape)
        sigma = torch.full((B,), float(s), device=self.device, dtype=torch.float32)
        cl = self.one_hot(labels).to(self.device) if self.num_classes else None
        if perturb:
            if not self._pag_blocks:
                raise ValueError("no attention block selected for PAG")
            for blk in self._pag_blocks:
                blk.forward = types.MethodType(_edm2_block_forward_identity_attention, blk)
        try:
            D = self.net(x.to(torch.float32), sigma, cl)
        finally:
            if perturb:
                for blk in self._pag_blocks:
                    blk.__dict__.pop("forward", None)          # back to the class method
        self.rows += B
        return D.reshape(B, -1).to(torch.float64)

    def decode(self, y):
        x = y.reshape(-1, *self.shape).to(torch.float32)
        if self.encoder is not None and hasattr(self.encoder, "decode"):
            return self.encoder.decode(x)
        return self.to_uint8(x)
