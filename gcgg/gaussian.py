"""Gaussian models of the data, written in an orthonormal basis in which the covariance is diagonal.

A model stores the data mean, optional class means, and a covariance Sigma = Q diag(lam) Q^T, where Q is given
implicitly by two maps
    fwd(v): (B, d) -> (B, m)   coordinates of v in the eigenbasis
    inv(z): (B, m) -> (B, d)   back to data space
and lam has one entry per coordinate (m = d, except for the low-rank model, whose representation is redundant;
see LowRank).  A spectral function f(Sigma) acts on v as inv(f(lam) * fwd(v)).  The Gaussian (Wiener) denoiser
and the exact Gaussian flow of the probability-flow ODE (paper, Eq. 3 and Prop. 3.2) are spectral functions:

    D_G(y, s)   = c + inv( g(s) * fwd(y - c) ),          g(s)        = lam / (lam + s^2)
    F(y; s1,s2) = c + inv( Phi(s1, s2) * fwd(y - c) ),   Phi(s1, s2) = sqrt((lam + s2^2) / (lam + s1^2))

with the center c = mean, or the class mean of the sample for class-conditional models.  Multipliers are
computed in float64 and cast to the dtype of the coordinates.

Kinds:  full     eigendecomposition of the full covariance (d x d basis)
        lowrank  top-k eigenpairs + isotropic tail (probabilistic PCA)
        diag     per-coordinate variances (identity basis)
        iso      a single variance (identity basis)
        dct      per-channel orthonormal 2-D DCT-II followed by a C x C colour eigenbasis per frequency
                 (stationary covariance, O(d log d + d C) per transform; implemented with dense DCT matrices)
"""
import math

import torch


def dct_matrix(n, dtype=torch.float64):
    """Orthonormal DCT-II matrix (rows are frequencies)."""
    k = torch.arange(n, dtype=dtype)[:, None]
    i = torch.arange(n, dtype=dtype)[None]
    D = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    D[0] /= math.sqrt(2.0)
    return D


class GaussianModel:
    kind = "base"

    def __init__(self, mean, lam, shape, class_means=None, device="cpu", basis_dtype=torch.float32):
        self.bdt = basis_dtype                    # dtype of the basis products (float64 in the exactness tests)
        self.shape = tuple(shape)
        self.d = int(math.prod(self.shape))
        self.device = torch.device(device)
        self.mean = mean.to(self.device, self.bdt).reshape(self.d)
        self.class_means = None if class_means is None else class_means.to(self.device, self.bdt).reshape(-1, self.d)
        self.lam = lam.to(self.device, torch.float64).clamp_min(0)

    # ---- basis (overridden) ----
    def fwd(self, v):
        raise NotImplementedError

    def inv(self, z):
        raise NotImplementedError

    # ---- spectral multipliers (float64, shape (m,)) ----
    def g(self, s):
        return self.lam / (self.lam + float(s) ** 2)

    def phi(self, s1, s2):
        """Exact Gaussian flow factor from noise level s1 to s2 (either direction; s2 may be 0)."""
        return torch.sqrt((self.lam + float(s2) ** 2) / (self.lam + float(s1) ** 2))

    def spectral(self, v, f):
        """f(Sigma) v for a multiplier vector f over lam."""
        z = self.fwd(v)
        return self.inv(z * f.to(z.dtype))

    # ---- centers ----
    def centers(self, labels=None, n=None):
        """Per-sample centers (B, d): class means if the model has them and labels are given, else the mean."""
        if labels is not None and self.class_means is not None:
            return self.class_means[labels.to(self.device)]
        n = n if n is not None else (len(labels) if labels is not None else 1)
        return self.mean.expand(n, self.d)

    # ---- Gaussian denoiser, flow, and samples ----
    def denoise(self, y, s, center):
        c = center.to(y.dtype)
        return c + self.spectral(y - c, self.g(s))

    def flow(self, y, s1, s2, center):
        c = center.to(y.dtype)
        return c + self.spectral(y - c, self.phi(s1, s2))

    def sqrt_marginal(self, xi, s, center):
        """center + (Sigma + s^2 I)^{1/2} xi: maps N(0, I) noise onto the Gaussian marginal at noise level s."""
        return center.to(xi.dtype) + self.spectral(xi, torch.sqrt(self.lam + float(s) ** 2))

    @property
    def m(self):
        return self.lam.numel()


class Full(GaussianModel):
    kind = "full"

    def __init__(self, mean, lam, U, shape, class_means=None, device="cpu", basis_dtype=torch.float32):
        super().__init__(mean, lam, shape, class_means, device, basis_dtype)
        self.U = U.to(self.device, self.bdt)

    def fwd(self, v):
        return (v.to(self.bdt) @ self.U).to(v.dtype)

    def inv(self, z):
        return (z.to(self.bdt) @ self.U.T).to(z.dtype)


class LowRank(GaussianModel):
    """Top-k eigenpairs (Uk, lam_k) and an isotropic tail with variance `tail` on the orthogonal complement.
    Coordinates: z = [Uk^T v, v - Uk Uk^T v] (size k + d); the tail block is already in data space, so every
    elementwise multiplier keeps it in the complement and inv(z) = Uk z[:k] + z[k:]."""
    kind = "lowrank"

    def __init__(self, mean, lam_k, Uk, tail, shape, class_means=None, device="cpu", basis_dtype=torch.float32):
        d = int(math.prod(shape))
        lam = torch.cat([lam_k.to(torch.float64), torch.full((d,), float(tail), dtype=torch.float64)])
        super().__init__(mean, lam, shape, class_means, device, basis_dtype)
        self.Uk = Uk.to(self.device, self.bdt)
        self.k = self.Uk.shape[1]
        self.tail = float(tail)

    def fwd(self, v):
        vb = v.to(self.bdt)
        a = vb @ self.Uk
        return torch.cat([a, vb - a @ self.Uk.T], dim=1).to(v.dtype)

    def inv(self, z):
        zb = z.to(self.bdt)
        return (zb[:, :self.k] @ self.Uk.T + zb[:, self.k:]).to(z.dtype)


class Diag(GaussianModel):
    """Identity basis: diagonal covariance (kind 'diag') or isotropic covariance (kind 'iso')."""

    def __init__(self, mean, var, shape, class_means=None, device="cpu", kind="diag", basis_dtype=torch.float32):
        super().__init__(mean, var, shape, class_means, device, basis_dtype)
        self.kind = kind

    def fwd(self, v):
        return v

    def inv(self, z):
        return z


class DCT(GaussianModel):
    """Stationary model: per-channel orthonormal 2-D DCT-II, then at each frequency (u, v) the eigenbasis V[u, v]
    (C x C) of the colour covariance.  e[u, v, c] are the eigenvalues.  Coordinates are ordered (u, v, c)."""
    kind = "dct"

    def __init__(self, mean, e, V, shape, class_means=None, device="cpu", basis_dtype=torch.float32):
        super().__init__(mean, e.reshape(-1), shape, class_means, device, basis_dtype)
        C, H, W = self.shape
        self.DH = dct_matrix(H).to(self.device, self.bdt)
        self.DW = dct_matrix(W).to(self.device, self.bdt)
        self.V = V.to(self.device, self.bdt)                                    # (H, W, C, C)

    def fwd(self, v):
        C, H, W = self.shape
        n = v.shape[0]
        X = v.to(self.bdt).reshape(n, C, H, W)
        Y = self.DH @ X @ self.DW.T                                              # (n, C, H, W)
        Z = torch.einsum("nchw,hwcd->nhwd", Y, self.V)                           # colour eigenbasis per frequency
        return Z.reshape(n, -1).to(v.dtype)

    def inv(self, z):
        C, H, W = self.shape
        n = z.shape[0]
        Z = z.to(self.bdt).reshape(n, H, W, C)
        Y = torch.einsum("nhwd,hwcd->nchw", Z, self.V)
        X = self.DH.T @ Y @ self.DW
        return X.reshape(n, -1).to(z.dtype)


# --------------------------------------------------------------------------------------------- loading


def load_stats(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def build(stats, kind="full", cond=False, rank=None, device="cpu", basis_dtype=torch.float32):
    """Gaussian model from a statistics file written by scripts/fit_gaussian.py (or a dict with the same keys).

    cond=False: mean and total covariance.  cond=True: class means and the pooled within-class covariance (needs a
    file fitted with labels).  kind in {full, lowrank, diag, iso, dct}; rank for lowrank.  The iso model uses the
    mean eigenvalue (tr Sigma / d); the low-rank tail is the mean of the remaining eigenvalues."""
    if isinstance(stats, str):
        stats = load_stats(stats)
    shape = tuple(stats["shape"])
    part = "within" if cond else "total"
    if cond and stats.get("within") is None:
        raise ValueError("the statistics file has no class-conditional (within-class) covariance")
    cm = stats.get("class_means") if cond else None
    mean = stats["mean"]
    kw = dict(class_means=cm, device=device, basis_dtype=basis_dtype)
    if kind in ("full", "lowrank", "iso"):
        lam, U = stats[part]["lam"].to(torch.float64), stats[part]["U"]
        order = torch.argsort(lam, descending=True)
        lam, U = lam[order], U[:, order]
        if kind == "full":
            return Full(mean, lam, U, shape, **kw)
        if kind == "lowrank":
            if rank is None:
                raise ValueError("lowrank needs rank")
            tail = float(lam[rank:].clamp_min(0).mean()) if rank < lam.numel() else 0.0
            return LowRank(mean, lam[:rank], U[:, :rank], tail, shape, **kw)
        v = float(lam.clamp_min(0).mean())
        return Diag(mean, torch.full((lam.numel(),), v, dtype=torch.float64), shape, kind="iso", **kw)
    if kind == "diag":
        return Diag(mean, stats["diag_" + part].to(torch.float64), shape, kind="diag", **kw)
    if kind == "dct":
        dc = stats["dct_" + part]
        return DCT(mean, dc["e"].to(torch.float64), dc["V"], shape, **kw)
    raise ValueError(f"unknown Gaussian kind {kind}")


def stats_from_moments(mean, cov, shape, class_means=None, within=None):
    """A statistics dict (the format of fit_gaussian.py, without DCT blocks) from explicit moments."""
    def eig(C):
        lam, U = torch.linalg.eigh(C.to(torch.float64))
        return {"lam": lam, "U": U}
    st = {"shape": tuple(shape), "mean": mean.to(torch.float64), "total": eig(cov),
          "diag_total": torch.diagonal(cov).to(torch.float64), "class_means": class_means, "within": None}
    if within is not None:
        st["within"] = eig(within)
        st["diag_within"] = torch.diagonal(within).to(torch.float64)
    return st


def from_moments(mean, cov, shape, kind="full", rank=None, device="cpu", class_means=None, basis_dtype=torch.float32):
    """Gaussian model from an explicit mean and covariance (tests, toy problems)."""
    return build(stats_from_moments(mean, cov, shape, class_means), kind=kind, rank=rank, device=device,
                 basis_dtype=basis_dtype)
