"""Noise-level grids s_0 > s_1 > ... > s_{N-1} > s_N = 0 in the variance-exploding parameterisation.

Two conventions for the end of a grid with N steps (make(..., end=...)):
  zero   s_N = 0: the last step maps y_{N-1} to the data (the 'final denoising step' of the paper is the first-order
         step from s_{N-1} to 0).  Flow-matching models (t = 1), EDM's Heun sampler, the official CAB code, the DDPM
         of the paper.
  smin   s_N = s_min > 0 and the sampler returns y(s_min) with no denoising step: the convention of the official
         DPM-Solver, UniPC, DEIS / iPNDM (diff-sampler) and DPM-Solver-v3 code on EDM models, whose published FIDs
         use N intervals from s_max to s_min.  Only for the 'edm', 'logsnr' and 'vp_time' families (N + 1 levels).
Flow-matching time is t = 1 / (1 + s).

  edm        Karras et al. (2022): s_i = (s_max^(1/rho) + i/(N-1) (s_min^(1/rho) - s_max^(1/rho)))^rho, i < N
  logsnr     uniform in log s between s_max and s_min (N levels)
  uniform_t  uniform in flow-matching time on [t_min, 1] (AREX, TorchCFM, SiT): t_i = t_min + i (1 - t_min) / N
  quad       quadratic DDPM time steps of DDIM (pilot study), for discrete-time eps models: needs abar
  cab_edm    the grid of the official CAB code: an (N+1)-level EDM grid whose smallest level is dropped
  hurault    the two-parameter family of Hurault et al. (2026, Eq. 11): s(t)^2 = c [1 + t/T ((1 + s_max^2/c)^(1/2b)
             - 1)]^(2b) - c, sampled at t/T = 1, (N-1)/N, ..., 1/N
  vp_time    uniform in t^(1/rho) of the VP time t in [eps_s, 1] whose sigma(t) runs from s_max to s_min (the
             'time_uniform' schedule of diff-sampler, rho = 2 = DEIS's quadratic time steps; vp_time() gives the map)
  flow_shift the grid of diffusers' flow-matching schedulers (use_flow_sigmas) with their time shift, SANA's released
             grid with shift 3: sigma = 1 - t = shift u / (1 + (shift - 1) u), s = sigma / (1 - sigma)
  list       explicit noise levels (comma-separated or a JSON file), 0 appended if missing
"""
import json
import math
import os

import numpy as np


def _finish(levels, zero=True):
    s = [float(v) for v in levels]
    if zero and s[-1] != 0.0:
        s.append(0.0)
    for a, b in zip(s[:-1], s[1:]):
        if not a > b:
            raise ValueError(f"noise levels must decrease strictly: {s}")
    return s


def edm(N, s_min=0.002, s_max=80.0, rho=7.0):
    if N == 1:
        return _finish([s_max])
    i = np.arange(N, dtype=np.float64)
    s = (s_max ** (1 / rho) + i / (N - 1) * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho
    return _finish(s)


def logsnr(N, s_min=0.002, s_max=80.0):
    if N == 1:
        return _finish([s_max])
    return _finish(np.exp(np.linspace(math.log(s_max), math.log(s_min), N)))


def vp_time(s_min=0.002, s_max=80.0, eps_s=1e-3):
    """The VP time of EDM / diff-sampler (solver_utils.edm2t): sigma(t)^2 = exp(beta_d t^2 / 2 + beta_min t) - 1 with
    sigma(eps_s) = s_min and sigma(1) = s_max.  Returns (sigma(t), dsigma/dt, t(sigma))."""
    beta_d = 2 * (math.log(s_min ** 2 + 1) / eps_s - math.log(s_max ** 2 + 1)) / (eps_s - 1)
    beta_min = math.log(s_max ** 2 + 1) - 0.5 * beta_d

    def sigma(t):
        return np.sqrt(np.expm1(0.5 * beta_d * t * t + beta_min * t))

    def dsigma(t):
        g = 0.5 * beta_d * t * t + beta_min * t
        return (beta_d * t + beta_min) * np.exp(g) / (2 * np.sqrt(np.expm1(g)))

    def t_of(sig):
        return (np.sqrt(beta_min ** 2 + 2 * beta_d * np.log1p(np.square(sig))) - beta_min) / beta_d
    return sigma, dsigma, t_of


def vp_time_grid(N, s_min=0.002, s_max=80.0, rho=2.0, eps_s=1e-3):
    """N levels uniform in t^(1/rho) from t = 1 (s_max) to t = eps_s (s_min), then 0."""
    sigma, _, _ = vp_time(s_min, s_max, eps_s)
    if N == 1:
        return _finish([s_max])
    i = np.arange(N, dtype=np.float64)
    t = (1 + i / (N - 1) * (eps_s ** (1 / rho) - 1)) ** rho
    return _finish(sigma(t))


def uniform_t(N, t_min=1e-3):
    t = t_min + np.arange(N, dtype=np.float64) * (1.0 - t_min) / N
    return _finish((1.0 - t) / t)


def quad(N, abar, t_max=800):
    """DDIM's quadratic time steps floor((j sqrt(t_max)/(N-1))^2), j = N-1..0, as noise levels s = sqrt((1-abar)/abar).
    Computed with torch.linspace in float64, exactly as the paper's CIFAR-10 code (integer truncation is sensitive
    to the last bit)."""
    import torch
    seq = sorted(set(int(v) for v in (torch.linspace(0, math.sqrt(t_max), N, dtype=torch.float64) ** 2)))
    if len(seq) != N:
        raise ValueError(f"quad grid with {N} levels has duplicates")
    ab = np.asarray(abar, dtype=np.float64)
    return _finish([math.sqrt((1 - ab[i]) / ab[i]) for i in reversed(seq)])


def cab_edm(N, s_min=0.002, s_max=80.0, rho=7.0):
    s = edm(N + 1, s_min, s_max, rho)                 # N+1 levels and 0
    return _finish(s[:-2] + [0.0])                    # drop the smallest positive level (CAB's merged final step)


def hurault(N, c=0.006, beta=7.0, s_max=80.0):
    q = np.arange(N, 0, -1, dtype=np.float64) / N     # t/T = 1, (N-1)/N, ..., 1/N
    base = (1.0 + s_max ** 2 / c) ** (1.0 / (2 * beta)) - 1.0
    s2 = c * (1.0 + q * base) ** (2 * beta) - c
    return _finish(np.sqrt(np.maximum(s2, 0.0)))


def flow_shift_sigmas(N, shift=3.0, num_train_timesteps=1000):
    """set_timesteps(N) of diffusers 0.35.2 with use_flow_sigmas, the same lines in DPMSolverMultistepScheduler and
    UniPCMultistepScheduler: (sigma_0 > ... > sigma_{N-1} as float32, the integer timesteps given to the network).  The
    timesteps are truncated, e.g. 899 at sigma = 0.8996."""
    alphas = np.linspace(1, 1 / num_train_timesteps, N + 1)
    sigmas = 1.0 - alphas
    sigmas = np.flip(shift * sigmas / (1 + (shift - 1) * sigmas))[:-1].copy()
    return sigmas.astype(np.float32), (sigmas * num_train_timesteps).astype(np.int64)


def flow_shift(N, shift=3.0):
    sig = flow_shift_sigmas(N, shift)[0].astype(np.float64)
    return _finish(sig / (1.0 - sig))


def from_list(spec):
    if os.path.isfile(spec):
        with open(spec) as f:
            obj = json.load(f)
        levels = obj["sigmas"] if isinstance(obj, dict) else obj
    else:
        levels = [float(v) for v in spec.split(",")]
    return _finish(levels)


def make(spec, N, defaults=None, abar=None, end="zero"):
    """spec: 'edm', 'edm:rho=5', 'logsnr', 'uniform_t:t_min=1e-3', 'quad', 'cab_edm', 'hurault:c=0.006,beta=7',
    'flow_shift:shift=3', 'list:<levels or json file>'.  defaults: model defaults (s_min, s_max, rho, t_min) overridden by the spec.
    end: 'zero' (s_N = 0) or 'smin' (N + 1 levels from s_max to s_min, no final 0; edm and logsnr only)."""
    kind, _, arg = spec.partition(":")
    if end not in ("zero", "smin"):
        raise ValueError(f"unknown grid end {end}")
    if end == "smin":
        if kind not in ("edm", "logsnr", "vp_time"):
            raise ValueError(f"grid end 'smin' is defined for the edm, logsnr and vp_time families, not '{spec}'")
        levels = make(spec, N + 1, defaults, abar)[:-1]          # N + 1 positive levels, s_max ... s_min
        return _finish(levels, zero=False)
    if kind == "list":
        return from_list(arg)
    kw = dict(defaults or {})
    if arg:
        for part in arg.split(","):
            k, v = part.split("=")
            kw[k.strip()] = float(v)
    if kind == "edm":
        return edm(N, kw.get("s_min", 0.002), kw.get("s_max", 80.0), kw.get("rho", 7.0))
    if kind == "logsnr":
        return logsnr(N, kw.get("s_min", 0.002), kw.get("s_max", 80.0))
    if kind == "uniform_t":
        return uniform_t(N, kw.get("t_min", 1e-3))
    if kind == "vp_time":
        return vp_time_grid(N, kw.get("s_min", 0.002), kw.get("s_max", 80.0), kw.get("vp_rho", 2.0))
    if kind == "quad":
        if abar is None:
            raise ValueError("quad grid needs the model's abar table")
        return quad(N, abar, int(kw.get("t_max", 800)))
    if kind == "cab_edm":
        return cab_edm(N, kw.get("s_min", 0.002), kw.get("s_max", 80.0), kw.get("rho", 7.0))
    if kind == "flow_shift":
        return flow_shift(N, kw.get("shift", 3.0))
    if kind == "hurault":
        return hurault(N, kw.get("c", 0.006), kw.get("beta", 7.0), kw.get("s_max", 80.0))
    raise ValueError(f"unknown grid {spec}")


def t_of_s(s):
    return 1.0 / (1.0 + s)


def s_of_t(t):
    return (1.0 - t) / t
