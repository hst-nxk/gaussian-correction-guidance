import math

import torch

from gcgg import gaussian
from gcgg.models.toy import GaussianMixture


def random_gaussian(d=6, seed=0, lam_range=(1e-3, 10.0), shape=None):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    lam = torch.logspace(math.log10(lam_range[0]), math.log10(lam_range[1]), d)
    cov = (Q * lam) @ Q.T
    mean = torch.randn(d, generator=g)
    G = gaussian.from_moments(mean, cov, shape or (d,), basis_dtype=torch.float64)
    return G, mean, cov


def random_mixture(d=3, seed=0, sep=1.5):
    g = torch.Generator().manual_seed(seed)
    covs = []
    for _ in range(2):
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        lam = torch.logspace(-2, 0, d)
        covs.append((Q * lam) @ Q.T)
    means = torch.randn(2, d, generator=g) * sep
    return GaussianMixture([0.4, 0.6], means, torch.stack(covs))


def moment_model(gmm, kind="full", rank=None):
    mu, cov = gmm.moments()
    return gaussian.from_moments(mu, cov, gmm.shape, kind=kind, rank=rank, basis_dtype=torch.float64), mu
