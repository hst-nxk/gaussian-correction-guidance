"""Gaussian mixtures with exact denoisers (tests, and the Gaussian-mixture study of Prop. A.1).

p(x) = sum_k pi_k N(m_k, C_k).  The noisy marginal at level s is sum_k pi_k N(m_k, C_k + s^2 I) and
D(y, s) = sum_k w_k(y) [m_k + C_k (C_k + s^2 I)^{-1} (y - m_k)],  w_k = posterior responsibility.
All computations in float64."""
import math

import torch

from .base import DiffusionModel


class GaussianMixture(DiffusionModel):
    prior = "ve"
    default_grid = "edm"

    def __init__(self, weights, means, covs, device="cpu", grid_defaults=None):
        super().__init__(device)
        self.pi = torch.as_tensor(weights, dtype=torch.float64, device=self.device)
        self.pi = self.pi / self.pi.sum()
        self.m = torch.as_tensor(means, dtype=torch.float64, device=self.device)          # (K, d)
        self.C = torch.as_tensor(covs, dtype=torch.float64, device=self.device)           # (K, d, d)
        K, d = self.m.shape
        self.shape = (d,)
        self.name = f"gmm{K}-d{d}"
        lam, U = torch.linalg.eigh(self.C)                                                # per component
        self.lam, self.U = lam.clamp_min(0), U
        if grid_defaults:
            self.grid_defaults = dict(grid_defaults)

    def moments(self):
        """Mean and covariance of the mixture (the moments of its Gaussian model)."""
        mu = (self.pi[:, None] * self.m).sum(0)
        dm = self.m - mu
        cov = (self.pi[:, None, None] * (self.C + dm[:, :, None] * dm[:, None, :])).sum(0)
        return mu, cov

    @torch.no_grad()
    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        s2 = float(s) ** 2
        y = y.to(torch.float64)
        B = y.shape[0]
        logp, means = [], []
        for k in range(self.m.shape[0]):
            dk = y - self.m[k]
            zk = dk @ self.U[k]                                                  # (B, d)
            var = self.lam[k] + s2
            logp.append(math.log(float(self.pi[k])) - 0.5 * (zk ** 2 / var).sum(1) - 0.5 * torch.log(2 * math.pi * var).sum())
            means.append(self.m[k] + (zk * (self.lam[k] / var)) @ self.U[k].T)
        w = torch.softmax(torch.stack(logp, 1), 1)                                       # (B, K)
        self.rows += B
        return (w[:, :, None] * torch.stack(means, 1)).sum(1)

    def sample_data(self, n, generator=None):
        k = torch.multinomial(self.pi, n, replacement=True, generator=generator)
        xi = torch.randn(n, self.m.shape[1], dtype=torch.float64, generator=generator)
        return self.m[k] + torch.einsum("nij,nj->ni", self.U[k] * self.lam[k].sqrt()[:, None, :], xi)

    def decode(self, y):
        return y


def gaussian(mean, cov, device="cpu"):
    """A single Gaussian: its exact denoiser is the Wiener denoiser D_G."""
    return GaussianMixture([1.0], mean[None], cov[None], device=device)
