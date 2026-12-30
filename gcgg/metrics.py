"""Metrics: FID and Inception score with the TorchScript Inception-v3 of StyleGAN2-ADA / EDM (a port of the TF
2015-12-05 graph used by the FID and ADM evaluators), FD_DINOv2 with the EDM2 protocol, and improved precision and
recall (Kynkaenniemi et al., 2019; k = 3) on Inception pool features as in the ADM evaluator.

Statistics are accumulated in float64 (sum and sum of outer products); pool features are kept in float16 for
precision / recall, and class probabilities for the Inception score.

SANA on MJHQ-30K uses the FID of the SANA toolkit instead (ToolkitInceptionDetector).
"""
import io
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

INCEPTION_URL = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"
PT_INCEPTION = "pt_inception-2015-12-05-6726825d.pth"
PT_INCEPTION_URL = f"https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/{PT_INCEPTION}"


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


def pytorch_fid_net(path):
    """The Inception-v3 of pytorch-fid (Apache-2.0), which the SANA toolkit vendors: torchvision's network with 1008
    classes whose average pooling ignores the padding and whose last block uses max pooling."""
    from torchvision.models import inception as tv

    class A(tv.InceptionA):
        def _forward(self, x):
            pool = self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
            return super()._forward(x)[:-1] + [pool]

    class C(tv.InceptionC):
        def _forward(self, x):
            pool = self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
            return super()._forward(x)[:-1] + [pool]

    class E(tv.InceptionE):
        def _forward(self, x):
            pool = self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
            return super()._forward(x)[:-1] + [pool]

    class EMax(tv.InceptionE):
        def _forward(self, x):
            return super()._forward(x)[:-1] + [self.branch_pool(F.max_pool2d(x, 3, 1, 1))]

    net = tv.Inception3(num_classes=1008, aux_logits=False, init_weights=False)
    net.Mixed_5b, net.Mixed_5c, net.Mixed_5d = A(192, 32), A(256, 64), A(288, 64)
    net.Mixed_6b, net.Mixed_6c, net.Mixed_6d, net.Mixed_6e = C(768, 128), C(768, 160), C(768, 160), C(768, 192)
    net.Mixed_7b, net.Mixed_7c = E(1280), EMax(2048)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    pool = torch.nn.MaxPool2d(3, 2)
    return torch.nn.Sequential(net.Conv2d_1a_3x3, net.Conv2d_2a_3x3, net.Conv2d_2b_3x3, pool, net.Conv2d_3b_1x1,
                               net.Conv2d_4a_3x3, pool, net.Mixed_5b, net.Mixed_5c, net.Mixed_5d, net.Mixed_6a,
                               net.Mixed_6b, net.Mixed_6c, net.Mixed_6d, net.Mixed_6e, net.Mixed_7a, net.Mixed_7b,
                               net.Mixed_7c, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()).eval().requires_grad_(False)


def jpeg_round_trip(img, quality=95):
    """(H, W, 3) uint8 -> the image that is read back after PIL has saved it as a JPEG file."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(buf))


class ToolkitInceptionDetector:
    """The FID features of the SANA toolkit (github.com/NVlabs/Sana @ e32b520, tools/metrics/pytorch-fid/compute_fid.py)
    on 512 x 512 images: [0, 1] float32, bilinear resize to 299 x 299, pytorch-fid's Inception.  features() first takes
    the samples through the quality-95 JPEG files in which the official AREX script stores them; image_features() takes
    images that already come from files (the references)."""
    name = "inception-pt"
    dim = 2048

    def __init__(self, path, device, chunk=50, workers=8):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path}: download {PT_INCEPTION_URL}")
        self.device, self.chunk = torch.device(device), chunk
        self.net = pytorch_fid_net(path).to(self.device, torch.float32)
        self.pool = ThreadPoolExecutor(workers)

    @torch.no_grad()
    def image_features(self, u8):
        if tuple(u8.shape[1:]) != (3, 512, 512):
            raise ValueError(f"the toolkit's FID is defined on 512 x 512 images, not {tuple(u8.shape[1:])}")
        out = []
        for x in u8.split(self.chunk):
            x = F.interpolate(x.to(self.device, torch.float32) / 255, size=(299, 299), mode="bilinear", align_corners=False)
            out.append(self.net(2 * x - 1))
        return torch.cat(out)

    def features(self, u8):
        imgs = list(self.pool.map(jpeg_round_trip, u8.permute(0, 2, 3, 1).cpu().numpy()))
        return self.image_features(torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2))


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
    if not np.isfinite(s).all():              # singular product (few samples): pytorch-fid adds 1e-6 to both diagonals
        eye = 1e-6 * np.eye(len(s1))
        s = scipy.linalg.sqrtm(np.dot(s1 + eye, s2 + eye))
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
