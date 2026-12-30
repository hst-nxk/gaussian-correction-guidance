"""AREX (Lin et al., 2026): exact affine transport under a moment-matched Gaussian surrogate plus a quadrature of the
residual field, with the per-direction residual-magnitude profile.  Port of the official implementation
(github.com/glasgow233/AREX, MIT licence, scripts/cifar10/arex_cifar10.py and scripts/imagenet/arex_sit.py), written
for any Gaussian model of gaussian.py and any denoiser.

Flow-matching coordinates x_t = (1 - t) x0 + t x1 (t = 1 is data), so x_t = t y and s = (1 - t) / t in the
variance-exploding coordinates of the rest of the package.  In the eigenbasis (z = fwd(x)) of the surrogate
covariance with eigenvalues lam and center m:

    sigma(t)^2 = (1 - t)^2 + t^2 lam,   k(t) = (-(1 - t) + t lam) / sigma(t)^2,
    v_G(t, z)  = m + k(t) (z - t m),    F(t, s) z = t m + sigma(t) / sigma(s) (z - s m).

Step n on the grid t_n < t_{n+1}: one network evaluation at the node u = t_n + rho (t_{n+1} - t_n), reached by the
affine transport; residual r = fwd(v) - v_G(u, .); then

    z_{n+1} = F(t_{n+1}, t_n) z_n + W0 r + [AB2] W1 f[u_n, u_{n-1}] + [AB3] W2 f[u_n, u_{n-1}, u_{n-2}],

with Newton divided differences f and weights W_j = int F(t_{n+1}, q) phi(q) / phi(u_n) pi_j(q) dq (160-point
trapezoid), pi_0 = 1, pi_1 = q - u_n, pi_2 = (q - u_n)(q - u_{n-1}), and phi the residual profile (1 without it).

Centers ('center_mode'):
  fixed   the center passed in (data mean m1 for unconditional models, class means for conditional ones)
  alpha   AREX-C: the first node is the grid point t_0 and the center is m1 + alpha (x1_hat(t_0) - m1), with
          x1_hat = x + (1 - t) v the endpoint prediction of the first evaluation and alpha a least-squares
          calibration (scripts/measure_profile.py --fit-alpha).
"""
import math

import torch


class Surrogate:
    def __init__(self, G, profile=None, nq=160):
        """G: gaussian.GaussianModel (its basis and eigenvalues).  profile: dict {'u': (S,), 'phi': (S, m)} or None."""
        self.G = G
        self.lam = G.lam.clamp_min(1e-8)                   # float64 (m,), with the floor of the official moments
        self.nq = nq
        self.UG = self.PHI = None
        if profile is not None:
            self.UG = profile["u"].to(G.device, torch.float64)
            self.PHI = profile["phi"].to(G.device, torch.float64)
        self._cache = {}

    # ---- closed-form Gaussian quantities (float64 multipliers) ----
    def sig(self, t):
        return torch.sqrt((1 - t) ** 2 + t ** 2 * self.lam)

    def k(self, t):
        return (-(1 - t) + t * self.lam) / self.sig(t) ** 2

    def prop(self, s, t, z, me):
        r = (self.sig(t) / self.sig(s)).to(z.dtype)
        return t * me + r * (z - s * me)

    def vG(self, t, z, me):
        return me + self.k(t).to(z.dtype) * (z - t * me)

    # ---- profile and quadrature weights ----
    def phi_at(self, u):
        """(nq,) -> (nq, m): piecewise-linear profile in u.  As in the official code, the interval index uses u clamped
        to the measured range and the weight the unclamped u, so the end segments are extrapolated linearly."""
        UG, PHI = self.UG, self.PHI
        i = torch.searchsorted(UG, u.clamp(UG[0], UG[-1]), right=True).clamp(1, len(UG) - 1)
        lo, hi = UG[i - 1], UG[i]
        f = ((u - lo) / (hi - lo).clamp_min(1e-12)).unsqueeze(-1)
        return PHI[i - 1] * (1 - f) + PHI[i] * f

    def wker(self, s, t, wfun=None, uref=None):
        """int_s^t F(t, q) [phi(q) / phi(uref)] [wfun(q)] dq per direction (trapezoid, nq points)."""
        q = torch.linspace(s, t, self.nq, device=self.lam.device, dtype=torch.float64)[:, None]
        lam = self.lam[None, :]
        w = torch.sqrt((1 - t) ** 2 + t ** 2 * lam) / torch.sqrt((1 - q) ** 2 + q ** 2 * lam)
        if self.PHI is not None and uref is not None:
            ref = self.phi_at(torch.tensor([uref], device=q.device, dtype=torch.float64)).clamp_min(1e-20)
            w = w * (self.phi_at(q.squeeze(1)) / ref)
        if wfun is not None:
            w = w * wfun(q)
        return torch.trapezoid(w, q.squeeze(1), dim=0)

    def weights(self, ts, us, scheme):
        key = (tuple(ts), tuple(us), scheme)
        if key not in self._cache:
            W0, W1, W2 = [], [], []
            for i in range(len(us)):
                s, t, u = ts[i], ts[i + 1], us[i]
                W0.append(self.wker(s, t, uref=u))
                W1.append(self.wker(s, t, lambda q, c=u: q - c, uref=u) if scheme in ("ab2", "ab3") and i >= 1 else None)
                W2.append(self.wker(s, t, lambda q, c=u, c1=us[i - 1]: (q - c) * (q - c1), uref=u)
                          if scheme == "ab3" and i >= 2 else None)
            self._cache[key] = (W0, W1, W2)
        return self._cache[key]


def velocity_from_denoiser(den):
    """v(x, t) = (D(x / t, (1 - t) / t) - x) / (1 - t) for a VE denoiser den(y, s)."""
    def vel(x, t):
        s = (1.0 - t) / t
        return (den(x / t, s) - x) / (1.0 - t)
    return vel


def sample(den, y0, sig, sur, scheme="ab2", rho=0.2, center=None, center_mode="fixed", m1=None, alpha=None):
    """AREX on the VE grid sig (s_0 > ... > s_N >= 0), one network evaluation per step.

    den(y, s): guided VE denoiser.  y0: (B, d) state at s_0.  sur: Surrogate.  scheme: 'one' (one-node rule),
    'ab2', 'ab3'.  center: (B, d) for center_mode 'fixed'; m1 (d,) and alpha for 'alpha'.  Returns y at s_N
    (s_N = 0 on flow-matching grids, t = 1; s_N = s_min on the EDM grids, see schedules.py)."""
    G = sur.G
    N = len(sig) - 1
    ts = [1.0 / (1.0 + float(s)) for s in sig]               # ts[-1] = 1 when s_N = 0
    vel = velocity_from_denoiser(den)
    first_at_grid = center_mode == "alpha"
    us = [ts[i] if (first_at_grid and i == 0) else ts[i] + rho * (ts[i + 1] - ts[i]) for i in range(N)]
    W0, W1, W2 = sur.weights(ts, us, scheme)
    x = ts[0] * y0
    z = G.fwd(x)
    me = G.fwd(center.to(x.dtype)) if center_mode == "fixed" else None
    hist = []
    for i in range(N):
        s, t, u = ts[i], ts[i + 1], us[i]
        zu = z if (first_at_grid and i == 0) else sur.prop(s, u, z, me)
        xu = G.inv(zu)
        v = vel(xu, u)                                       # the step's network evaluation
        if me is None:                                       # AREX-C center from the first evaluation
            m1x = m1.to(x.dtype)
            me = G.fwd(m1x + alpha * ((xu + (1 - u) * v) - m1x))
        r = G.fwd(v) - sur.vG(u, zu, me)
        step = sur.prop(s, t, z, me) + W0[i].to(z.dtype) * r
        if scheme in ("ab2", "ab3") and hist:
            u1, r1 = hist[-1]
            f01 = (r - r1) / (u - u1)
            step = step + W1[i].to(z.dtype) * f01
            if scheme == "ab3" and len(hist) >= 2 and W2[i] is not None:
                u2, r2 = hist[-2]
                f012 = (f01 - (r1 - r2) / (u1 - u2)) / (u - u2)
                step = step + W2[i].to(z.dtype) * f012
        z = step
        hist = (hist + [(u, r)])[-2:]
    return G.inv(z) / ts[-1]                                 # y = x / t at s_N (x_1 = y when s_N = 0)


@torch.no_grad()
def measure_profile(batches, sig0, G, steps=50, center_mode="fixed", m1=None, alpha=None):
    """Residual profile phi_j(u) = RMS over samples of r_j(u) along Euler trajectories of the guided field with
    `steps` uniform steps in t from t_0 = 1 / (1 + sig0) to 1 (the official measure_phi).

    batches: iterable of (den, y0, center): the guided VE denoiser of the batch (it carries the labels), the (B, d)
    initial states at sig0, and the (B, d) centers for center_mode 'fixed' (None for 'alpha')."""
    t0 = 1.0 / (1.0 + float(sig0))
    ug = torch.linspace(t0, 1.0, steps + 1, dtype=torch.float64)[:-1]
    h = (1.0 - t0) / steps
    sur = Surrogate(G)
    acc = torch.zeros(steps, G.m, dtype=torch.float64, device=G.device)
    n = 0
    for den, y0, center in batches:
        vel = velocity_from_denoiser(den)
        x = t0 * y0
        me = G.fwd(center.to(x.dtype)) if center_mode == "fixed" else None
        for j in range(steps):
            u = float(ug[j])
            v = vel(x, u)
            if me is None:
                m1x = m1.to(x.dtype)
                me = G.fwd(m1x + alpha * ((x + (1 - u) * v) - m1x))
            rr = (G.fwd(v) - sur.vG(u, G.fwd(x), me)).to(torch.float64)
            acc[j] += rr.pow(2).sum(0)
            x = x + h * v
        n += y0.shape[0]
    return {"u": ug, "phi": (acc / n).sqrt().float().cpu(), "n": n, "steps": steps, "t0": t0}
