"""Metrics: FID and Inception score with the TorchScript Inception-v3 of StyleGAN2-ADA / EDM (a port of the TF
2015-12-05 graph used by the FID and ADM evaluators), FD_DINOv2 with the EDM2 protocol, and improved precision and
recall (Kynkaenniemi et al., 2019; k = 3) on Inception pool features as in the ADM evaluator.

Statistics are accumulated in float64 (sum and sum of outer products); pool features are kept in float16 for
precision / recall, and class probabilities for the Inception score.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

INCEPTION_URL = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"


class InceptionDetector:
    """uint8 NCHW images of any size -> 2048-d pool features and 1008-way class probabilities (the network resizes
    to 299 x 299 itself)."""
    name = "inception"
    dim = 2048

    def __init__(self, path, device):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path}: download {INCEPTION_URL}")
        self.device = torch.device(device)
        self.net = torch.jit.load(path, map_location=self.device).eval()

    @torch.no_grad()
    def features(self, u8):
        return self.net(u8.to(self.device), return_features=True).to(torch.float32)

    @torch.no_grad()
    def probs(self, u8):
        return self.net(u8.to(self.device), no_output_bias=True).to(torch.float32)


class DINOv2Detector:
    """DINOv2 ViT-L/14 (torch.hub) with the preprocessing of EDM2's calculate_metrics.py: bicubic antialiased
    resize to 224 x 224, scaling to [0, 1], ImageNet normalisation; 1024-d class-token features."""
    name = "dinov2"
    dim = 1024

    def __init__(self, device, tf32=None):
        self.device = torch.device(device)
        self.model = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitl14", trust_repo=True, verbose=False,
                                    skip_validation=True).to(self.device).eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).reshape(1, -1, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).reshape(1, -1, 1, 1)
        # TF32 matrix products make ViT-L/14 about 8x faster on A100/H100 (features change by ~1e-3 relative);
        # GCGG_DINOV2_TF32=0 keeps strict float32, as in EDM2's reference statistics.
        self.tf32 = os.environ.get("GCGG_DINOV2_TF32", "1") != "0" if tf32 is None else bool(tf32)

    @torch.no_grad()
    def features(self, u8):
        x = u8.to(self.device, torch.float32)
        x = F.interpolate(x, size=(224, 224), mode="bicubic", antialias=True)
        x = (x / 255 - self.mean) / self.std
        prev = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        if self.tf32:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        try:
            return self.model(x).to(torch.float32)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


class StatsAccumulator:
    """Running sum and sum of outer products in float64 (exact mean and covariance of all features)."""

    def __init__(self, dim, device):
        self.n = 0
        self.s1 = torch.zeros(dim, dtype=torch.float64, device=device)
        self.s2 = torch.zeros(dim, dim, dtype=torch.float64, device=device)

    def add(self, f):
        f = f.to(torch.float64)
        self.n += f.shape[0]
        self.s1 += f.sum(0)
        self.s2 += f.T @ f

    def state(self):
        return {"n": self.n, "s1": self.s1.cpu(), "s2": self.s2.cpu()}


def merge_states(states):
    n = sum(st["n"] for st in states)
    s1 = sum(st["s1"].to(torch.float64) for st in states)
    s2 = sum(st["s2"].to(torch.float64) for st in states)
    return n, s1, s2


def mu_sigma(n, s1, s2):
    mu = s1 / n
    sigma = (s2 - n * torch.outer(mu, mu)) / (n - 1)
    return mu.numpy(), sigma.numpy()


def frechet_distance(mu1, s1, mu2, s2):
    """||mu1 - mu2||^2 + tr(S1 + S2 - 2 (S1 S2)^(1/2)), as in EDM's fid.py."""
    import scipy.linalg
    m = np.square(mu1 - mu2).sum()
    s = scipy.linalg.sqrtm(np.dot(s1, s2))    # same value as EDM's disp=False (deprecated in SciPy 1.18)
    return float(np.real(m + np.trace(s1 + s2 - s * 2)))


def inception_score(probs, splits=10):
    """StyleGAN2-ADA's inception_score.py (mean and std over splits, samples in seed order)."""
    p = probs.astype(np.float64)
    n = len(p)
    scores = []
    for i in range(splits):
        part = p[i * n // splits:(i + 1) * n // splits]
        kl = part * (np.log(np.maximum(part, 1e-30)) - np.log(np.mean(part, axis=0, keepdims=True)))
        scores.append(np.exp(np.mean(np.sum(kl, axis=1))))
    return float(np.mean(scores)), float(np.std(scores))


@torch.no_grad()
def _radii(A, k=3, chunk=2048):
    n = len(A)
    r = torch.empty(n, device=A.device)
    for i in range(0, n, chunk):
        dd = torch.cdist(A[i:i + chunk], A)
        idx = torch.arange(i, min(i + chunk, n), device=A.device)
        dd[torch.arange(len(idx), device=A.device), idx] = float("inf")       # exclude the point itself
        r[i:i + chunk] = dd.topk(k, largest=False).values[:, -1]
    return r


@torch.no_grad()
def _coverage(B, A, rA, chunk=2048):
    hit = torch.zeros(len(B), dtype=torch.bool, device=B.device)
    for i in range(0, len(B), chunk):
        hit[i:i + chunk] = (torch.cdist(B[i:i + chunk], A) <= rA[None, :]).any(1)
    return float(hit.float().mean())


def precision_recall(fake, real, k=3, device="cuda"):
    """Improved precision (fake inside the real manifold) and recall (real inside the fake manifold)."""
    dev = device if torch.cuda.is_available() else "cpu"
    R = torch.as_tensor(real, dtype=torch.float32, device=dev)
    Fk = torch.as_tensor(fake, dtype=torch.float32, device=dev)
    return _coverage(Fk, R, _radii(R, k)), _coverage(R, Fk, _radii(Fk, k))


class FeatureSet:
    """Everything sample.py keeps per rank: float64 statistics per detector, float16 pool features (P/R) and
    Inception probabilities (IS)."""

    def __init__(self, detectors, device, keep_pool=True, keep_probs=True):
        self.det = detectors
        self.acc = {d.name: StatsAccumulator(d.dim, device) for d in detectors}
        self.keep_pool, self.keep_probs = keep_pool, keep_probs
        self.pool, self.probs = [], []

    def add(self, u8):
        for d in self.det:
            f = d.features(u8)
            self.acc[d.name].add(f)
            if d.name == "inception":
                if self.keep_pool:
                    self.pool.append(f.to(torch.float16).cpu())
                if self.keep_probs:
                    self.probs.append(d.probs(u8).to(torch.float16).cpu())

    def state(self):
        st = {"stats": {k: a.state() for k, a in self.acc.items()}}
        if self.pool:
            st["pool"] = torch.cat(self.pool)
        if self.probs:
            st["probs"] = torch.cat(self.probs)
        return st
