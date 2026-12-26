"""Probability-flow ODE solvers in the variance-exploding form, with the Gaussian correction (GC).

State y = x + s * eps, flattened to (B, d).  A grid is s_0 > ... > s_{N-1} > s_N = 0 (schedules.py); den(y, s)
returns the denoiser output D (B, d) and costs one network evaluation (NFE).  eps = (y - D) / s.

GC (paper, Sec. 4.2 and App. B).  Every state a solver produces is a linear combination of earlier states y(sigma),
denoiser outputs D(sigma) and noise predictions eps(sigma) whose coefficients sum to one (eps counts zero).  On the
Gaussian part, with all earlier quantities taken on the exact Gaussian flow through the step's anchor y_k (the
surrogate history), each of them is a per-eigendirection multiple of z_k = Q^T (y_k - c):

    y(sigma) -> Phi(s_k, sigma) z_k,   D(sigma) -> g(sigma) Phi(s_k, sigma) z_k,
    eps(sigma) -> (1 - g(sigma)) Phi(s_k, sigma) z_k / sigma.

The surrogate value of the combination is therefore c + Q (M * z_k) with a closed-form vector M, and GC adds the
solver's exact Gaussian error  Q ((Phi(s_k, s_out) - M) * z_k)  to every produced state, including intermediate
stages at which the network is evaluated (Heun's predictor, UniPC's predictor).  With D = D_G every GC iterate lies
on the exact flow (Prop. 4.2(i)); the cost is two basis products per produced state and no network evaluation.
As in the paper's Algorithm 1, the final step to s = 0 is not corrected unless GC(..., final=True).

Solvers (NFE = number of steps N unless noted):
  ddim                       DDIM = first-order DPM-Solver++ = Euler in s
  dpmpp2m, dpmpp3m           DPM-Solver++ multistep (Lu et al.), data prediction; lower order at the start and at
                             the last two steps (diffusers convention); the step to s = 0 is first order
  unipc                      UniPC (Zhao et al.) with the UniC corrector, data prediction, variant bh1 | bh2,
                             order p (official implementation's coefficients)
  deis                       DEIS (Zhang & Chen): Adams-Bashforth on eps with exponential-integrator weights, the
                             Lagrange basis in a time variable: VP time t (tAB, the DEIS of diff-sampler's
                             published EDM numbers), flow time, or s itself (rho-AB).  order = number of nodes:
                             3 (default) is tAB2 of Zhang & Chen, who count the polynomial degree, 4 is tAB3
  ipndm                      improved PNDM: fixed Adams-Bashforth coefficients on eps in s (max order 4)
  heun                       EDM's deterministic Heun (Karras et al., Alg. 1); 2N - 1 NFE on a grid ending at 0,
                             2N NFE on a grid ending at s_min (no Euler step).  flow=True (flow-matching
                             models): the trapezoidal rule in flow time t on the velocity, as TorchCFM / SiT
  cab                        CAB-2 / CAB-3 (Roy & Nair): AB in s plus gamma * h * (eps - linear extrapolation)
  addim                      adjusted DDIM (Heek et al.): inflates the eps term to the posterior-variance norm (no GC)
  ge, ge2m                   Gaussian exponential integrator (paper App. B.2; unprofiled VE analogue of AREX)
  ddim_eta                   stochastic DDIM; with GC the noise also gets the missing Gaussian transition covariance
  cas                        covariance-aware sampling (Schioppa et al.): DDIM with a posterior sample of x from one
                             JVP per step and a ConvDCT-diagonal covariance (no GC); 2N NFE
"""
import math

import numpy as np
import torch


# ============================================================================================= GC machinery


class GC:
    """Gaussian correction for one batch.  gauss: a gaussian.GaussianModel; center: (B, d) per-sample centers.
    final=False (the paper's Algorithm 1): the step to s = 0 is left uncorrected, so the sampler returns
    D(y_K, s_K) as the base solver does; final=True also corrects it (then every iterate, including the output, lies on
    the exact Gaussian flow when D = D_G)."""

    def __init__(self, gauss, center, final=False, s_min=0.0, rank=0.0, dirs="top", dirs_seed=0,
                 history="surrogate"):
        self.G = gauss
        self.c = center
        self.final = final
        self.s_min = float(s_min)          # ablation: correct only the steps that end at s >= s_min
        # spectral restriction: correct only the leading eigen-directions (rank >= 1: their number; 0 < rank < 1: a
        # fraction of them; 0: all).  The Gaussian flow is diagonal in the eigenbasis, so the uncorrected directions
        # simply follow the base solver.
        m = gauss.lam.numel()
        self.k = m if not rank else min(m, int(round(rank * m)) if rank < 1 else int(rank))
        # ablation of the choice of directions (the method uses dirs='top', the leading ones): the k trailing ones,
        # or k directions drawn at random (dirs_seed).  Needs eigenvalues in decreasing order (--gauss full).
        if dirs not in ("top", "bottom", "random"):
            raise ValueError(f"dirs must be top, bottom or random, not {dirs}")
        self.keep = None
        if dirs != "top" and self.k < m:
            if getattr(gauss, "kind", "") != "full":
                raise ValueError("bottom / random directions need the full Gaussian model (sorted eigenvalues)")
            if dirs == "bottom":
                idx = torch.arange(m - self.k, m)
            else:
                idx = torch.randperm(m, generator=torch.Generator().manual_seed(int(dirs_seed)))[:self.k]
            self.keep = torch.zeros(m, dtype=torch.bool)
            self.keep[idx] = True
            self.keep = self.keep.to(gauss.lam.device)
        # ablation of the history (the method uses 'surrogate': every earlier quantity taken on the exact Gaussian
        # flow through the anchor y_k).  'actual': the Gaussian solver is applied to the actual earlier states,
        # i.e. D_G and eps_G evaluated at the states y_j at which the network was evaluated.  Only for solvers that
        # evaluate the network at their anchors (DDIM, DPM-Solver++, DEIS, iPNDM); a stage without a recorded state
        # raises an error.
        if history not in ("surrogate", "actual"):
            raise ValueError(f"history must be surrogate or actual, not {history}")
        self.history = history
        self.zh = {}
        self.s_a = None
        self.z_a = None

    def anchor(self, y, s):
        self.s_a = float(s)
        self.z_a = self.G.fwd(y - self.c.to(y.dtype))
        if self.history == "actual":
            self.zh[self.s_a] = self.z_a

    def mult(self, kind, sigma):
        G = self.G
        phi = G.phi(self.s_a, sigma)
        if kind == "y":
            return phi
        if kind == "D":
            return G.g(sigma) * phi
        if kind == "eps":
            return (1.0 - G.g(sigma)) * phi / sigma
        raise ValueError(kind)

    @staticmethod
    def local_mult(G, kind, sigma):
        """Multiplier of the Gaussian quantity of `kind` at a state z taken at noise level sigma (no flow)."""
        if kind == "y":
            return torch.ones_like(G.lam)
        if kind == "D":
            return G.g(sigma)
        if kind == "eps":
            return (1.0 - G.g(sigma)) / sigma
        raise ValueError(kind)

    def _restrict(self, f):
        """Zero the uncorrected directions of a multiplier (m,) or of coordinates (B, m)."""
        if self.keep is not None:
            return f * self.keep.to(f.dtype)
        if self.k < f.shape[-1]:
            f = f.clone()
            f[..., self.k:] = 0
        return f

    def correct(self, value, terms, s_out):
        if s_out == 0.0 and not self.final:
            return value
        if 0.0 < s_out < self.s_min:
            return value
        wsum = 0.0
        for c, kind, sigma in terms:
            wsum += c if kind in ("y", "D") else 0.0
        if self.history == "surrogate":
            M = torch.zeros_like(self.G.lam)
            for c, kind, sigma in terms:
                M = M + c * self.mult(kind, sigma)
            f = (self.G.phi(self.s_a, s_out) - M).to(self.z_a.dtype)
            out = value + self.G.inv(self.z_a * self._restrict(f))
        else:
            zt = self.z_a * self.G.phi(self.s_a, s_out).to(self.z_a.dtype)
            for c, kind, sigma in terms:
                z = self.zh.get(float(sigma))
                if z is None:
                    raise ValueError(f"GC with the actual history: no recorded state at sigma = {sigma}")
                zt = zt - c * z * self.local_mult(self.G, kind, sigma).to(z.dtype)
            out = value + self.G.inv(self._restrict(zt))
        if abs(wsum - 1.0) > 1e-9:                 # never for consistent solvers; kept for generality
            out = out + (1.0 - wsum) * self.c.to(value.dtype)
        return out


class Combo:
    """value = sum_j c_j q_j, remembering (c_j, kind_j, sigma_j) for GC."""

    def __init__(self):
        self.val = None
        self.terms = []

    def add(self, c, q, kind, sigma):
        c = float(c)
        self.val = q * c if self.val is None else self.val + q * c
        self.terms.append((c, kind, float(sigma)))
        return self

    def done(self, gc, s_out):
        return self.val if gc is None else gc.correct(self.val, self.terms, s_out)


def _eps(y, D, s):
    return (y - D) / s


def lagrange_integrals(nodes, a, b):
    """int_a^b l_j(x) dx for the Lagrange basis on `nodes` (float64, exact polynomial integration)."""
    nodes = [float(v) for v in nodes]
    out = []
    for j, xj in enumerate(nodes):
        others = [xm for m, xm in enumerate(nodes) if m != j]
        poly = np.poly1d([1.0])
        den = 1.0
        for xm in others:
            poly = poly * np.poly1d([1.0, -xm])
            den *= (xj - xm)
        P = np.polyint(poly)
        out.append((P(b) - P(a)) / den)
    return out


def _lower_order(order, k, N, nhist):
    """Order of DPM-Solver++ at step k of N: warm-up from the available history and lower_order_final as in the
    DPM-Solver++ baseline of the DPM-Solver-v3 code (codebases/edm/samplers/dpm_solver.py, which produced the
    published EDM numbers: step_order = min(order, steps + 1 - step) at every number of steps; the original
    dpm_solver_pytorch.py restricts this to steps < 10): first order at the last step, at most 2 at the
    second-to-last.  A step to s = 0 is first order in any case (handled by the caller).  UniPC: the same rule
    (uni_pc.py)."""
    return min(order, nhist, N - k)


# ============================================================================================= solvers


def ddim(den, y, sig, gc=None, **_):
    return dpmpp(den, y, sig, gc=gc, order=1)


def _dpmpp_coefs(p, h, hs):
    """Coefficients on (D_k, D_{k-1}, D_{k-2}) of DPM-Solver++ multistep in VE form (alpha = 1, sigma = s).
    h = log(s_k / s_{k+1}); hs[0] = log(s_{k-1}/s_k), hs[1] = log(s_{k-2}/s_{k-1})."""
    phi1 = math.expm1(-h)                                    # a - 1
    if p == 1:
        return [-phi1]
    if p == 2:
        r0 = hs[0] / h
        return [-phi1 * (1 + 0.5 / r0), phi1 * 0.5 / r0]
    r0, r1 = hs[0] / h, hs[1] / h
    D1_0 = np.array([1 / r0, -1 / r0, 0.0])
    D1_1 = np.array([0.0, 1 / r1, -1 / r1])
    D1 = D1_0 + r0 / (r0 + r1) * (D1_0 - D1_1)
    D2 = (D1_0 - D1_1) / (r0 + r1)
    phi2 = phi1 / h + 1.0
    phi3 = phi2 / h - 0.5
    c = -phi1 * np.array([1.0, 0.0, 0.0]) + phi2 * D1 - phi3 * D2
    return list(c)


def dpmpp(den, y, sig, gc=None, order=2, **_):
    N = len(sig) - 1
    hist = []                                                # (s, D), newest last
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        D = den(y, s)
        hist = (hist + [(s, D)])[-3:]
        if gc is not None:
            gc.anchor(y, s)
        cb = Combo()
        if sn == 0.0:
            cb.add(1.0, D, "D", s)
        else:
            p = _lower_order(order, k, N, len(hist))
            h = math.log(s / sn)
            hs = [math.log(hist[-2 - j][0] / hist[-1 - j][0]) for j in range(p - 1)]
            cb.add(sn / s, y, "y", s)
            for j, cj in enumerate(_dpmpp_coefs(p, h, hs)):
                cb.add(cj, hist[-1 - j][1], "D", hist[-1 - j][0])
        y = cb.done(gc, sn)
    return y


def dpmpp2m(den, y, sig, gc=None, **_):
    return dpmpp(den, y, sig, gc=gc, order=2)


def dpmpp3m(den, y, sig, gc=None, **_):
    return dpmpp(den, y, sig, gc=gc, order=3)


def _unipc_coefs(p, lam_hist, lam_t, variant, corrector):
    """UniPC (data prediction) coefficients, following the official implementation (uni_pc.py,
    multistep_uni_pc_bh_update).  lam_hist: log-SNR (lambda = -log s) of the stored outputs, newest last
    (lam_hist[-1] = lambda of m0).  Returns (coefficients on m0, m_{-1}, ..., m_{-(p-1)}, [m_new]) of the
    increment x_t - a x, where a = s_{k+1} / s_k."""
    lam0 = lam_hist[-1]
    h = lam_t - lam0
    rks = [(lam_hist[-1 - i] - lam0) / h for i in range(1, p)] + [1.0]
    hh = -h
    h_phi_1 = math.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1.0
    fact = 1
    B_h = hh if variant == "bh1" else math.expm1(hh)
    R, b = [], []
    for i in range(1, p + 1):
        R.append([rk ** (i - 1) for rk in rks])
        b.append(h_phi_k * fact / B_h)
        fact *= (i + 1)
        h_phi_k = h_phi_k / hh - 1.0 / fact
    R = np.array(R, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    n = p + (1 if corrector else 0)
    coef = np.zeros(n)
    coef[0] = -h_phi_1                                       # (1 - a) m0
    if not corrector:
        if p >= 2:
            rhos = np.array([0.5]) if p == 2 else np.linalg.solve(R[:-1, :-1], b[:-1])
            for i in range(1, p):                            # D1_i = (m_{-i} - m0) / rk_i
                coef[i] += -B_h * rhos[i - 1] / rks[i - 1]
                coef[0] -= -B_h * rhos[i - 1] / rks[i - 1]
        return coef
    rhos_c = np.array([0.5]) if p == 1 else np.linalg.solve(R, b)
    for i in range(1, p):
        coef[i] += -B_h * rhos_c[i - 1] / rks[i - 1]
        coef[0] -= -B_h * rhos_c[i - 1] / rks[i - 1]
    coef[p] += -B_h * rhos_c[-1]                             # D1_t = m_new - m0
    coef[0] -= -B_h * rhos_c[-1]
    return coef


def unipc(den, y, sig, gc=None, order=3, variant="bh2", **_):
    N = len(sig) - 1
    hist = [(sig[0], den(y, sig[0]))]                        # model outputs at the predicted states, newest last
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        if gc is not None:
            gc.anchor(y, s)
        p = min(order, len(hist), N - k)                     # lower_order_final as in uni_pc.py / diffusers
        if sn == 0.0:
            y = Combo().add(1.0, hist[-1][1], "D", s).done(gc, sn)
            break
        a = sn / s
        lam_hist = [-math.log(h_[0]) for h_ in hist[-p:]]
        cp = _unipc_coefs(p, lam_hist, -math.log(sn), variant, corrector=False)
        cb = Combo().add(a, y, "y", s)
        for j in range(p):
            cb.add(cp[j], hist[-1 - j][1], "D", hist[-1 - j][0])
        y_pred = cb.done(gc, sn)
        if k == N - 1:
            y = y_pred
            break
        m_new = den(y_pred, sn)                              # the next step's model output (no extra NFE)
        cc = _unipc_coefs(p, lam_hist, -math.log(sn), variant, corrector=True)
        cb = Combo().add(a, y, "y", s)
        for j in range(p):
            cb.add(cc[j], hist[-1 - j][1], "D", hist[-1 - j][0])
        cb.add(cc[p], m_new, "D", sn)
        y = cb.done(gc, sn)
        hist = (hist + [(sn, m_new)])[-max(order, 1):]
    return y


_GL = np.polynomial.legendre.leggauss(64)


def deis_weights(nodes_s, s, sn, time="s", vp=None):
    """int_s^sn l_j(tau(u)) du over the interval in s, with l_j the Lagrange basis on the time values tau of
    nodes_s; i.e. int ds/dtau l_j(tau) dtau.  time: 's' (rho-AB, exact), 'flow' (tau = 1 / (1 + s)) or 'vp'
    (tau = VP time of schedules.vp_time, vp = (sigma, dsigma, t_of)); 64-point Gauss-Legendre in tau."""
    if time == "s":
        return lagrange_integrals(nodes_s, s, sn)
    if time == "flow":
        tau = lambda v: 1.0 / (1.0 + v)
        dsdtau = lambda t: -1.0 / (t * t)
    elif time == "vp":
        tau = lambda v: float(vp[2](v))
        dsdtau = vp[1]
    else:
        raise ValueError(time)
    a, b = tau(s), tau(sn)
    taus = [tau(v) for v in nodes_s]
    x, w = _GL
    q = 0.5 * (b - a) * x + 0.5 * (a + b)
    f = dsdtau(q) * 0.5 * (b - a) * w
    out = []
    for j, tj in enumerate(taus):
        lj = np.ones_like(q)
        for m, tm in enumerate(taus):
            if m != j:
                lj = lj * (q - tm) / (tj - tm)
        out.append(float((f * lj).sum()))
    return out


def deis(den, y, sig, gc=None, order=3, time="s", vp=None, **_):
    N = len(sig) - 1
    hist = []                                                # (s, eps)
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        D = den(y, s)
        hist = (hist + [(s, _eps(y, D, s))])[-order:]
        if gc is not None:
            gc.anchor(y, s)
        p = min(order, len(hist))
        C = deis_weights([hist[-1 - j][0] for j in range(p)], s, sn, time, vp)
        cb = Combo().add(1.0, y, "y", s)
        for j in range(p):
            cb.add(C[j], hist[-1 - j][1], "eps", hist[-1 - j][0])
        y = cb.done(gc, sn)
    return y


_IPNDM = {1: [1.0], 2: [1.5, -0.5], 3: [23 / 12, -16 / 12, 5 / 12], 4: [55 / 24, -59 / 24, 37 / 24, -9 / 24]}


def ipndm(den, y, sig, gc=None, order=4, **_):
    N = len(sig) - 1
    hist = []
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        D = den(y, s)
        hist = (hist + [(s, _eps(y, D, s))])[-order:]
        if gc is not None:
            gc.anchor(y, s)
        p = min(order, len(hist))
        cb = Combo().add(1.0, y, "y", s)
        for j, cj in enumerate(_IPNDM[p]):
            cb.add((sn - s) * cj, hist[-1 - j][1], "eps", hist[-1 - j][0])
        y = cb.done(gc, sn)
    return y


def heun(den, y, sig, gc=None, flow=False, **_):
    """EDM's Heun: Euler predictor and trapezoidal corrector on dy/ds = eps, the last step to s = 0 Euler only.
    flow=True: the trapezoidal rule on dx/dt = v in flow-matching time (x = t y, t = 1 / (1 + s),
    v = (x - eps) / t), i.e. x'' = x + dt/2 (v(x, t) + v(x', t')) with the Euler predictor x' (identical to the Euler
    step in s); in y it reads y'' = y + dt/(2 t') (1/t' - 2/t) eps - dt/(2 t'^2) eps'."""
    N = len(sig) - 1
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        e = _eps(y, den(y, s), s)
        if gc is not None:
            gc.anchor(y, s)
        h = sn - s
        y1 = Combo().add(1.0, y, "y", s).add(h, e, "eps", s).done(gc, sn)
        if sn == 0.0:
            y = y1
            continue
        e1 = _eps(y1, den(y1, sn), sn)
        if flow:
            t, tn = 1.0 / (1.0 + s), 1.0 / (1.0 + sn)
            dt = tn - t
            c0, c1 = dt / (2 * tn) * (1.0 / tn - 2.0 / t), -dt / (2 * tn * tn)
        else:
            c0, c1 = 0.5 * h, 0.5 * h
        y = Combo().add(1.0, y, "y", s).add(c0, e, "eps", s).add(c1, e1, "eps", sn).done(gc, sn)
    return y


def cab(den, y, sig, gc=None, order=2, gamma=0.9, flow_start=False, **_):
    """CAB-p following the official implementation (github.com/Anuska-Roy/CAB @ 941180a).  EDM (generate_cab.py):
    Euler at the first step, AB2 at the second, then AB_p in s plus gamma * h * (eps_k - eps_ext),
    eps_ext = (1 + r') eps_{k-1} - r' eps_{k-2}, r' = h_{k-1} / h_{k-2}.  The AB weights are exact Lagrange
    integrals (identical to the closed forms of the official code).  flow_start=True (flow-matching models, as the
    official scheduling_cab.py with prediction_type='flow_prediction'): the first two steps are taken on the velocity
    in sigma = 1 - t = s / (1 + s) instead, Euler and then AB2 with the fixed weights 3/2, -1/2; from the third step
    on, CAB runs in lambda = sigma / alpha = s on eps, as above."""
    N = len(sig) - 1
    hist = []                                                # (s, eps)
    y_prev = None
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        h = sn - s
        y_cur = y
        hist = (hist + [(s, _eps(y, den(y, s), s))])[-3:]
        if gc is not None:
            gc.anchor(y, s)
        if flow_start and k < 2:
            # x = alpha y, alpha = 1 - sigma = 1 / (1 + s); v = eps - D = (1 + s) eps - y; x' = x + dsig * v_mix
            a, an = 1.0 / (1.0 + s), 1.0 / (1.0 + sn)
            ds = sn / (1.0 + sn) - s / (1.0 + s)
            w = [1.0] if k == 0 else [1.5, -0.5]
            e0 = hist[-1][1]
            cb = Combo().add((a - w[0] * ds) / an, y, "y", s).add(w[0] * ds * (1.0 + s) / an, e0, "eps", s)
            if k == 1:
                sp, ep = hist[-2]
                cb.add(w[1] * ds * (1.0 + sp) / an, ep, "eps", sp).add(-w[1] * ds / an, y_prev, "y", sp)
            y_prev = y_cur
            y = cb.done(gc, sn)
            continue
        y_prev = y_cur
        cb = Combo().add(1.0, y, "y", s)
        p = 1 if k == 0 else (2 if k == 1 else order)
        C = lagrange_integrals([hist[-1 - j][0] for j in range(p)], s, sn)
        for j in range(p):
            cb.add(C[j], hist[-1 - j][1], "eps", hist[-1 - j][0])
        if k >= 2 and gamma != 0.0:
            (s2, e2), (s1, e1), (_, e0) = hist[-3], hist[-2], hist[-1]
            rp = (s - s1) / (s1 - s2)
            cb.add(gamma * h, e0, "eps", s).add(-gamma * h * (1 + rp), e1, "eps", s1).add(gamma * h * rp, e2, "eps", s2)
        y = cb.done(gc, sn)
    return y


def addim(den, y, sig, gc=None, xvar=None, final_mean=False, **_):
    """Adjusted DDIM (Heek et al. 2024, Alg. 3) in VE form:
         y' = D + sqrt(s'^2 + d (1 - s'/s)^2 xvar(s) / ||eps||^2) eps,   eps = (y - D) / s
    xvar(s): per-dimension posterior variance of x given y (analytic: 0.1 v s^2 / (v + s^2) with v = 0.5;
    or eta * measured MSE of the denoiser, see scripts/calibrate_addim.py).  As in Alg. 3 the update is applied at
    every step, the last one included, so the output keeps a residual of norm sqrt(d xvar(s_{N-1})): negligible
    with the 64 steps or more of its authors, not with 5 - 20.  final_mean=True: the last step is plain DDIM (an
    option of ours, chosen on held-out seeds like the other baselines' parameters)."""
    if gc is not None:
        raise ValueError("aDDIM is a baseline; GC is not defined for it")
    if xvar is None:
        xvar = lambda s: 0.1 * 0.5 * s * s / (0.5 + s * s)
    N = len(sig) - 1
    d = y.shape[1]
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        D = den(y, s)
        e = _eps(y, D, s)
        if final_mean and k == N - 1:
            y = D + sn * e
            break
        zvar = (1.0 - sn / s) ** 2 * float(xvar(s))
        nrm2 = (e * e).sum(1, keepdim=True).clamp_min(1e-20)
        y = D + torch.sqrt(sn * sn + d * zvar / nrm2) * e
    return y


def _ge_coeffs(lam, s1, s2):
    """Exact Gaussian flow Phi and the exponential-integrator weight Psi of a residual held constant (App. B.2)."""
    r = lam.sqrt()
    phi = torch.sqrt((lam + s2 ** 2) / (lam + s1 ** 2))
    exact = (torch.asinh(r / s2) - torch.asinh(r / s1)) / r.clamp_min(1e-300)
    series = (1 / s2 - 1 / s1) - lam * (1 / s2 ** 3 - 1 / s1 ** 3) / 6
    psi = torch.sqrt(lam + s2 ** 2) * torch.where(r / s2 < 1e-4, series, exact)
    return phi, psi


def ge(den, y, sig, gc=None, order=1, gauss=None, center=None, **_):
    """GE (order 1) and GE-2M (order 2): z' = Phi z + Psi n with n = Q^T (D - D_G); needs the Gaussian model."""
    G = gauss
    N = len(sig) - 1
    c = center.to(y.dtype)
    prev = None
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        D = den(y, s)
        z = G.fwd(y - c)
        n = G.fwd(D - c) - z * G.g(s).to(z.dtype)
        if sn == 0.0:
            y = D
            break
        nc = n
        if order == 2 and prev is not None:
            r = math.log(prev[0] / s) / math.log(s / sn)
            nc = (1 + 0.5 / r) * n - (0.5 / r) * prev[1]
        phi, psi = _ge_coeffs(G.lam, s, sn)
        y = c + G.inv(z * phi.to(z.dtype) + nc * psi.to(z.dtype))
        prev = (s, n)
    return y


def ddim_eta(den, y, sig, gc=None, eta=1.0, noise=None, **_):
    """Stochastic DDIM in VE form: y' = D + sqrt(s'^2 - c^2) eps + c xi, c = eta s' sqrt(1 - s'^2 / s^2).
    noise(k, j) returns standard normal noise (B, d) for step k and stream j (reproducible per sample).
    With GC, the exact Gaussian transition has the same mean but the extra covariance (1 - a')^2 V(s), where
    a' = sqrt(s'^2 - c^2) / s and V(s) = Sigma (Sigma + s^2)^{-1} s^2 is the posterior covariance; GC adds it."""
    N = len(sig) - 1
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        D = den(y, s)
        e = _eps(y, D, s)
        cn = eta * sn * math.sqrt(max(0.0, 1.0 - (sn / s) ** 2))
        ap = math.sqrt(max(0.0, sn * sn - cn * cn))
        y_new = D + ap * e
        if cn > 0:
            y_new = y_new + cn * noise(k, 0).to(y.dtype)
        if gc is not None and (sn > 0.0 or gc.final):
            G = gc.G
            v = G.lam * (s * s) / (G.lam + s * s)
            y_new = y_new + G.spectral(noise(k, 1).to(y.dtype), (1.0 - ap / s) * torch.sqrt(v))
        y = y_new
    return y


def cas(den, y, sig, gc=None, jvp=None, noise=None, shape=None, block=8, first_step_var=0.1, var_cap=1e4,
        final_mean=False, **_):
    """Covariance-aware sampling (Schioppa et al., 2026, App. C) in VE form.  Each step is the DDIM update with the
    data prediction replaced by a sample of N(D, C), C = Cov[x | y] = s^2 dD/dy (Tweedie):

        x = D + fourier_scale(C eps, eps),   y' = x + (s'/s) (y - x),   eps ~ N(0, I) (one Hutchinson probe),

    where C eps is one Jacobian-vector product of the denoiser and fourier_scale shapes the probe to the variances
    estimated per ConvDCT frequency (convdct.py).  first_step_var > 0: the first step uses x = D + sqrt(v) eps (the
    fixed first-step variance of the reference code, default 0.1: at the largest noise level s^2 dD/dy amplifies the
    network's Jacobian error by s^2).  As in the reference code the last step also uses the sampled x, so the output
    keeps a posterior sample at s_{N-1} (exact for the true posterior, a residual noise for its Gaussian
    approximation at 5 - 20 NFE); final_mean=True uses x = D there (one evaluation, no JVP; an option of ours,
    chosen on held-out seeds).  Two evaluations per
    step (the JVP counts as one, as in the paper).  jvp(y, s, v) -> (D, dD/dy v); noise(k, j) -> (B, d) noise."""
    if gc is not None:
        raise ValueError("CAS is a baseline; GC is not defined for it")
    from .convdct import ConvDCT, fourier_scale
    B = y.shape[0]
    conv = ConvDCT(block, y.device, y.dtype)
    N = len(sig) - 1
    for k in range(N):
        s, sn = sig[k], sig[k + 1]
        e = noise(k, 0).to(y.dtype)
        if final_mean and k == N - 1:
            x = den(y, s)
        elif k == 0 and first_step_var > 0:
            x = den(y, s) + math.sqrt(first_step_var) * e
        else:
            D, Jv = jvp(y, s, (s * s) * e)
            x = D + fourier_scale(Jv.reshape(B, *shape), e.reshape(B, *shape), conv, var_cap).reshape(B, -1)
        y = x + (sn / s) * (y - x)
    return y


SOLVERS = {
    "ddim": ddim, "dpmpp2m": dpmpp2m, "dpmpp3m": dpmpp3m, "unipc": unipc, "deis": deis, "ipndm": ipndm,
    "heun": heun, "cab": cab, "addim": addim, "ge": ge, "ge2m": lambda *a, **k: ge(*a, **{**k, "order": 2}),
    "ddim_eta": ddim_eta, "cas": cas,
}

# network evaluations for a grid with N steps
def nfe_of(solver, N):
    return 2 * N - 1 if solver == "heun" else (2 * N if solver == "cas" else N)


def cas_cost(N, first_step_var=0.0, final_mean=False):
    """Network evaluations of CAS with N steps: 2 per step (evaluation + JVP), 1 for a first step with a fixed
    variance (no JVP) and 1 for a final_mean last step (no JVP)."""
    if N == 1:
        return 1 if (first_step_var > 0 or final_mean) else 2
    return 2 * N - int(first_step_var > 0) - int(bool(final_mean))


def steps_for_nfe(solver, nfe, first_step_var=0.0, final_mean=False):
    """Number of steps N such that the solver uses at most `nfe` evaluations (Heun: 2N - 1; CAS: cas_cost)."""
    if solver == "heun":
        return (nfe + 1) // 2
    if solver == "cas":
        N = 1
        while cas_cost(N + 1, first_step_var, final_mean) <= nfe:
            N += 1
        return N
    return nfe


def run(name, den, y, sig, gc=None, **opts):
    if name not in SOLVERS:
        raise ValueError(f"unknown solver {name}; choose from {sorted(SOLVERS)}")
    return SOLVERS[name](den, y, sig, gc=gc, **opts)
