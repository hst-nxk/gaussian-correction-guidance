"""ConvDCT of Schioppa et al. (2026, App. C): an orthonormal b x b DCT-II kernel slid over every b x b window of each
channel ('VALID' convolution).  forward: (B, C, H, W) -> (B, C, b*b, H-b+1, W-b+1).  inverse: the adjoint divided by
F^T F 1 (the number of windows that cover each pixel), as in the authors' VJP-based inverse."""
import torch

from .gaussian import dct_matrix


class ConvDCT:
    def __init__(self, block=8, device="cpu", dtype=torch.float64):
        D = dct_matrix(block, dtype)                                     # (k, n) orthonormal
        kern = D[:, None, :, None] * D[None, :, None, :]                 # (k1, k2, n1, n2)
        self.w = kern.reshape(block * block, 1, block, block).to(device)
        self.b = block
        self._norm = {}

    def forward(self, x):
        B, C, H, W = x.shape
        y = torch.nn.functional.conv2d(x.reshape(B * C, 1, H, W), self.w.to(x.dtype))
        return y.reshape(B, C, self.b * self.b, H - self.b + 1, W - self.b + 1)

    def adjoint(self, y):
        B, C, F, h, w = y.shape
        x = torch.nn.functional.conv_transpose2d(y.reshape(B * C, F, h, w), self.w.to(y.dtype))
        return x.reshape(B, C, h + self.b - 1, w + self.b - 1)

    def inverse(self, y):
        B, C, F, h, w = y.shape
        key = (h, w, y.dtype, y.device)
        if key not in self._norm:
            ones = torch.ones(1, 1, h + self.b - 1, w + self.b - 1, dtype=y.dtype, device=y.device)
            self._norm[key] = self.adjoint(self.forward(ones))
        return self.adjoint(y) / self._norm[key]


def fourier_scale(dx, eps, conv, var_cap=1e4, avg_dim=1):
    """The generalised Hutchinson estimator of the authors' `fourier`: per window and frequency, the variance
    var_f = mean_C(eps_f * (C eps)_f) (clipped to [0, var_cap]) and eps2_f = mean_C(eps_f^2); returns the sample
    inverse(eps_f * sqrt(var_f / eps2_f)), whose covariance approximates C in the ConvDCT domain."""
    dx_f = conv.forward(dx)
    eps_f = conv.forward(eps)
    var_f = (eps_f * dx_f).mean(dim=avg_dim, keepdim=True).clamp(0.0, var_cap)
    eps2_f = (eps_f ** 2).mean(dim=avg_dim, keepdim=True).clamp_min(1e-6)
    return conv.inverse(eps_f * torch.sqrt(var_f / eps2_f))
