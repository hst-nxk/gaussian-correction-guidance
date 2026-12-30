"""One batch of samples for a method configuration: noise and labels from per-sample seeds, Gaussian model and
centers, grid, prior (or Gaussian start, or teleportation), guidance, solver with or without GC, or AREX."""
import contextlib
import json
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from . import arex as arex_mod
from . import schedules, solvers
from .guidance import Guided, Term
from .utils import StackedRandomGenerator


@dataclass
class Method:
    solver: str = "dpmpp2m"           # a key of solvers.SOLVERS, or 'arex'
    gc: bool = False
    gc_final: bool = False            # also correct the step to s = 0 (the paper's Algorithm 1 does not)
    gc_s_min: float = 0.0             # ablation: GC only on steps that end at s >= gc_s_min
    gc_rank: float = 0.0              # GC only on the leading eigen-directions (count, or fraction if < 1; 0 = all)
    gc_dirs: str = "top"              # ablation: which gc_rank directions (top = leading; bottom; random)
    gc_dirs_seed: int = 0             # seed of the random directions
    gc_history: str = "surrogate"     # ablation: surrogate (the method) | actual (Gaussian solver on the actual states)
    nfe: int = 10
    grid: str = ""                    # schedules.make spec; '' = the model's default grid
    order: int = 0                    # 0 = the solver's default
    variant: str = "bh2"              # UniPC
    gamma: float = 0.9                # CAB defect-correction weight
    eta: float = 1.0                  # DDIM-eta
    prior: str = "model"              # 'model' or 'gauss' (start from the Gaussian model's exact marginal)
    teleport: float = 0.0             # > 0: exact Gaussian flow from s_max to this noise level, then the solver
    center: str = "auto"              # auto | mean | class | cfg  (Gaussian surrogate / GG center per sample), or
                                      # alpha: AREX-C's center from the solver's own first evaluation (GC only)
    arex_scheme: str = "ab2"          # one | ab2 | ab3
    arex_rho: float = 0.2
    arex_center: str = "fixed"        # fixed (the centers above) | alpha (AREX-C)
    addim_xvar: str = ""              # json with {'s': [...], 'xvar': [...]} from calibrate_addim.py; '' = analytic
    cas_block: int = 8                # CAS: ConvDCT block size
    cas_first_var: float = 0.1        # CAS: fixed variance of the first step (reference default; 0 = off)
    cas_jvp: str = "auto"             # CAS: autograd (torch.func.jvp) | fd (one-sided finite difference) | auto
    deis_time: str = "auto"           # DEIS basis time: vp (tAB) | flow | s (rho-AB) | auto (vp on EDM models, flow on
                                      # flow-matching models, s otherwise)
    grid_end: str = "auto"            # auto (grid_spec) | zero | smin (ablation of the convention, EDM grids)
    timesteps: str = "auto"           # network timesteps of SANA: auto | int | float (network_timesteps)
    sadrift_strength: float = 0.75   # SADrift (solver 'sadrift', SiT only): drift strength (0 = raw Heun)
    sadrift_ou: bool = False          # SADrift: the authors' optional calibrated OU variant
    final_mean: bool = False          # aDDIM / CAS: the last step uses the posterior mean D (plain DDIM) instead of
                                      # the inflated / sampled update of the paper (held-out choice, see solvers.py)
    terms: list = field(default_factory=list)   # guidance.Term list

    def tag(self):
        t = f"{self.solver}"
        if self.solver == "arex":
            t += f"-{self.arex_scheme}-rho{self.arex_rho:g}" + ("-C" if self.arex_center == "alpha" else "")
        if self.order:
            t += f"-o{self.order}"
        if self.solver == "unipc":
            t += f"-{self.variant}"
        if self.solver == "cab":
            t += f"-g{self.gamma:g}"
        if self.solver == "ddim_eta":
            t += f"-eta{self.eta:g}"
        if self.solver == "cas":
            t += f"-b{self.cas_block}-v{self.cas_first_var:g}"
        if self.solver == "deis" and self.deis_time != "auto":
            t += f"-{self.deis_time}"
        if self.solver == "sadrift":
            t += f"-s{self.sadrift_strength:g}" + ("-ou" if self.sadrift_ou else "")
        if self.solver in ("addim", "cas") and self.final_mean:
            t += "-fmean"
        if self.timesteps != "auto":
            t += f"-t{self.timesteps}"
        if self.gc:
            t += "+gcF" if self.gc_final else "+gc"
            if self.center == "alpha":
                t += "-C"
            if self.gc_s_min:
                t += f"-smin{self.gc_s_min:g}"
            if self.gc_rank:
                t += f"-r{self.gc_rank:g}"
            if self.gc_dirs != "top":
                t += f"-{self.gc_dirs}" + (f"{self.gc_dirs_seed}" if self.gc_dirs == "random" else "")
            if self.gc_history != "surrogate":
                t += f"-hist-{self.gc_history}"
        for term in self.terms:
            t += f"+{term.kind}{term.w:g}"
            if (term.t_lo, term.t_hi) != (0.0, 1.0):
                t += f"[{term.t_lo:g},{term.t_hi:g}]"
        if self.prior == "gauss":
            t += "+gstart"
        if self.teleport:
            t += f"+tele{self.teleport:g}"
        if self.grid:
            t += "+" + self.grid.replace(":", "_").replace(",", "_").replace("=", "")[:40]
        if self.grid_end != "auto":
            t += f"+end-{self.grid_end}"
        return t + f"_nfe{self.nfe}"


# Variance-exploding (EDM / EDM2) models: the grid each solver is run on when --grid is not given, as in the authors'
# code and published EDM results (DPM-Solver-v3, Table 1; diff-sampler, README, 'General Settings').  DPM-Solver++
# and UniPC: uniform logSNR; DEIS: tAB on quadratic VP time steps; the others: EDM's rho = 7 polynomial (also AREX,
# whose authors report no EDM results).  protocol/64_baseline_settings.sh selects the time steps on held-out seeds.
# Every solver except Heun and CAB integrates N intervals from
# s_max to s_min and returns y(s_min) (no denoising step; schedules.py, end='smin').  Heun as in the Heun baseline of
# the DPM-Solver-v3 code (codebases/edm/samplers/heun.py), which produced its published EDM numbers: an even budget
# of 2N NFE is N Heun steps to s_min; an odd budget 2N + 1 adds EDM's final Euler step to 0 (EDM's own sampler).
# CAB keeps its official grid (cab_edm, ends at 0).  aDDIM and CAS inject a scalar posterior variance along the noise
# direction, which inflates the low-variance directions; they rely on a last step from a large noise level to s = 0
# to remove it (flow grids end with such a step).  On EDM their grid is therefore selected on held-out seeds among
# edm, logsnr and uniform_t (the flow grid sigma = (1 - t) / t, last step from about 0.25 to 0); see 00_prepare_*.sh.
# Flow-matching and DDPM models use their own grid, which ends at s = 0 (t = 1).
VE_GRID = {"dpmpp2m": "logsnr", "dpmpp3m": "logsnr", "unipc": "logsnr", "deis": "vp_time", "dpmv3": "logsnr"}
ZERO_END = ("cab",)


def grid_spec(model, method):
    """(spec, end) of the grid of this method on this model."""
    if model.prior == "ve" and model.default_grid == "edm":
        spec = method.grid or VE_GRID.get(method.solver, "edm")
        kind = spec.partition(":")[0]
        end = "smin" if kind in ("edm", "logsnr", "vp_time") and method.solver not in ZERO_END else "zero"
        if method.solver == "heun" and method.nfe % 2 == 1:
            end = "zero"
        if method.grid_end != "auto":
            end = method.grid_end
        return spec, end
    return method.grid or model.default_grid, "zero"


def deis_options(model, method):
    t = method.deis_time
    if t == "auto":
        t = "flow" if model.prior == "fm" else ("vp" if model.prior == "ve" and model.default_grid == "edm" else "s")
    out = {"time": t}
    if t == "vp":
        gd = model.grid_defaults
        out["vp"] = schedules.vp_time(gd.get("s_min", 0.002), gd.get("s_max", 80.0))
    return out


def build_grid(model, method):
    spec, end = grid_spec(model, method)
    N = method.nfe if method.solver == "arex" else solvers.steps_for_nfe(
        method.solver, method.nfe, first_step_var=method.cas_first_var, final_mean=method.final_mean)
    if method.solver == "heun" and end == "smin":
        N = method.nfe // 2                                  # N full Heun steps, 2N NFE
    defaults = dict(model.grid_defaults)
    if method.teleport:
        defaults["s_max"] = float(method.teleport)
        defaults["t_min"] = 1.0 / (1.0 + float(method.teleport))
    if method.teleport and spec.partition(":")[0] not in ("edm", "logsnr", "uniform_t", "cab_edm", "hurault"):
        raise ValueError(f"teleportation needs a grid that starts at s_max (edm, logsnr, uniform_t, cab_edm, "
                         f"hurault), not '{spec}'")
    return schedules.make(spec, N, defaults, abar=getattr(model, "abar", None), end=end)


def network_timesteps(model, method, sig):
    """{noise level: timestep given to the network}, or None for the model's own map.  SanaPipeline truncates the
    timesteps of its factory grid to integers.  Its schedulers (DPM-Solver++, UniPC) run with them here, alone and with
    GC; the official AREX sampler calls the network with 1000 sigma.  --timesteps int | float overrides this."""
    if not model.integer_timesteps or method.timesteps == "float":
        return None
    kind, _, arg = grid_spec(model, method)[0].partition(":")
    if method.timesteps == "auto" and (method.solver == "arex" or kind != "flow_shift"):
        return None
    if kind != "flow_shift" or method.solver == "arex":
        raise ValueError("integer timesteps are those of the flow_shift grid, at whose levels AREX does not evaluate")
    shift = float(arg.partition("=")[2]) if arg else model.grid_defaults["shift"]
    levels = [s for s in sig if s > 0.0]
    return dict(zip(levels, schedules.flow_shift_sigmas(len(levels), shift)[1].tolist()))


def center_from_first(den, gc, m1, alpha):
    """den with a side effect on its first call: gc.c = m1 + alpha (D(y_0, s_0) - m1), AREX-C's center of every sample.
    Every solver evaluates the network at (y_0, s_0) before it uses the center, so this costs no evaluation."""
    def wrapped(y, s):
        D = den(y, s)
        if gc.c is None:
            gc.c = m1 + alpha * (D - m1)
        return D
    wrapped.nfe_source = getattr(den, "nfe_source", den)
    return wrapped


def make_labels(model, seeds, rnd, mode="balanced"):
    if not model.num_classes:
        return None
    if mode == "balanced":
        return torch.as_tensor(seeds, device=model.device) % model.num_classes
    if mode == "random":                                     # EDM2 convention: drawn after the noise
        return rnd.randint(model.num_classes, size=[len(seeds)], device=model.device)
    return torch.full((len(seeds),), int(mode), device=model.device)


def make_centers(G, labels, n, mode="auto", cfg_w=0.0):
    if G is None or mode == "alpha":                         # alpha: set during sampling (center_from_first)
        return None
    if mode == "mean" or labels is None or G.class_means is None:
        if mode in ("class", "cfg") and (labels is None or G.class_means is None):
            raise ValueError(f"center '{mode}' needs class labels and a class-conditional Gaussian model")
        return G.mean.expand(n, G.d).to(torch.float64)
    cm = G.class_means[labels.to(G.device)].to(torch.float64)
    if mode == "cfg":
        return cm + cfg_w * (cm - G.mean.to(torch.float64))
    return cm


def addim_xvar_fn(path):
    if not path:
        return None
    with open(path) as f:
        tab = json.load(f)
    ls = np.log(np.asarray(tab["s"], dtype=np.float64))
    xv = np.asarray(tab["xvar"], dtype=np.float64)
    order = np.argsort(ls)
    ls, xv = ls[order], xv[order]
    return lambda s: float(np.interp(math.log(s), ls, xv))


def make_jvp(den, mode, model=None, fd_rel=1e-2):
    """(y, s, v) -> (D(y, s), dD/dy v) for CAS.  autograd: torch.func.jvp through the guided denoiser (one pass with
    dual numbers, inside model.jvp_context()); fd: (D(y + h v) - D(y)) / h with |h v| = fd_rel * s per sample (one
    extra forward); auto: autograd, falling back to fd (for the rest of the process) for networks without
    forward-mode support.  The JVP counts as one extra evaluation, as in Schioppa et al."""
    counter = den.nfe_source if hasattr(den, "nfe_source") else den
    ctx = getattr(model, "jvp_context", None) or contextlib.nullcontext

    def fd(y, s, v):
        D = den(y, s)
        rms = v.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-30)
        h = fd_rel * float(s) / rms
        return D, (den(y + h * v, s) - D) / h

    def jvp(y, s, v):
        m = "fd" if (mode == "auto" and getattr(model, "_cas_fd", False)) else mode
        if m in ("autograd", "auto"):
            n0, r0 = counter.nfe, getattr(model, "rows", 0)
            try:
                with ctx():
                    out = torch.func.jvp(lambda yy: den(yy, s), (y,), (v,))
                counter.nfe += 1
                return out
            except (NotImplementedError, RuntimeError) as e:
                if m == "autograd":
                    raise
                counter.nfe = n0
                if model is not None:
                    model.rows = r0
                    model._cas_fd = True
                print(f"CAS: forward-mode AD failed ({type(e).__name__}: {str(e)[:160]}); using finite differences",
                      flush=True)
        return fd(y, s, v)
    return jvp


class Sampler:
    """Holds the model, the Gaussian model, the guiding network and the AREX surrogate; draws batches."""

    def __init__(self, model, method, G=None, gnet=None, labels="balanced", profile=None, alpha=None):
        self.model, self.m, self.G, self.gnet, self.labels_mode = model, method, G, gnet, labels
        if method.solver == "sadrift":                       # its own uniform grid in t (gcgg/sadrift.py)
            from .sadrift import nodes_for_nfe
            if method.gc or method.prior != "model" or method.teleport or not str(getattr(model, "name", "")).startswith("sit"):
                raise ValueError("SADrift runs as released: SiT, no GC, model prior, no teleportation")
            n = nodes_for_nfe(method.nfe)
            self.sig = [float(k) / (n - 1) for k in range(n)]   # t, not sigma
        else:
            self.sig = build_grid(model, method)
        if method.solver == "dpmv3":                         # official sampler and statistics (gcgg/dpmv3.py)
            from . import dpmv3
            if method.gc or method.grid or method.grid_end != "auto" or method.prior != "model":
                raise ValueError("DPM-Solver-v3 runs as released: its own logSNR steps, model prior, no GC")
            self.v3 = dpmv3.build(model, method.nfe, float(method.teleport) or dpmv3.S_MAX,
                                  getattr(model, "third_party", "third_party"))
            if method.teleport:
                self.sig = [float(t) for t in self.v3.timesteps]   # the tabulated levels nearest to the grid
        self.sur = None
        self.alpha = alpha
        if method.solver == "arex":
            if G is None:
                raise ValueError("AREX needs a Gaussian model")
            self.sur = arex_mod.Surrogate(G, profile)
            if method.arex_center == "alpha" and alpha is None:
                raise ValueError("AREX-C needs alpha (scripts/measure_profile.py --fit-alpha)")
        if (method.gc or method.prior == "gauss" or method.teleport or method.solver in ("ge", "ge2m")) and G is None:
            raise ValueError("this method needs a Gaussian model (--stats)")
        if method.center == "alpha":
            if method.gc and alpha is None:
                raise ValueError("--center alpha needs alpha (--profile of a file fitted with alpha)")
            if (method.prior == "gauss" or method.teleport or method.solver in ("ge", "ge2m")
                    or (method.solver == "arex" and method.arex_center != "alpha")
                    or any(t.kind in ("gg", "mean") for t in method.terms)):
                raise ValueError("--center alpha is known only after the first evaluation: GC and AREX-C only")
        self.timesteps = network_timesteps(model, method, self.sig)
        self.xvar = addim_xvar_fn(method.addim_xvar)
        self.cfg_w = next((t.w for t in method.terms if t.kind == "cfg"), 0.0)

    def initial(self, xi, centers):
        """Initial state at sig[0] (with teleportation: drawn at the model's s_max and moved by the Gaussian flow)."""
        m = self.m
        if m.teleport:
            s_hi = float(self.model.grid_defaults["s_max"])
            y = self._prior(xi, s_hi, centers)
            return self.G.flow(y, s_hi, self.sig[0], centers)
        return self._prior(xi, self.sig[0], centers)

    def _prior(self, xi, s0, centers):
        if self.m.prior == "gauss":
            return self.G.sqrt_marginal(xi, s0, centers)
        return self.model.prior_scale(s0) * xi

    @torch.no_grad()
    def sample(self, seeds, timer=None):
        model, m = self.model, self.m
        B = len(seeds)
        model.timesteps = self.timesteps
        rnd = StackedRandomGenerator(model.device, seeds)
        xi = model.noise(seeds, rnd).reshape(B, -1).to(torch.float64)
        labels = make_labels(model, seeds, rnd, self.labels_mode)
        centers = make_centers(self.G, labels, B, m.center, self.cfg_w)
        den = Guided(model, labels, m.terms, self.G, centers, self.gnet)
        den.stop_weak = m.solver == "cas"
        if timer is not None:
            inner = den

            def den(y, s, _inner=inner):
                with timer("network"):
                    return _inner(y, s)
            den.nfe_source = inner
        if m.solver == "sadrift":
            from . import sadrift
            if labels is None:
                raise ValueError("SADrift needs class labels")
            y, nfe = sadrift.sample(model, xi, labels, m, timer, getattr(model, "third_party", "third_party"))
            return y, labels, nfe
        y = self.initial(xi, centers)
        if m.solver == "arex":
            y = arex_mod.sample(den, y, self.sig, self.sur, m.arex_scheme, m.arex_rho, center=centers,
                                center_mode=m.arex_center, m1=self.G.mean.to(torch.float64), alpha=self.alpha)
        elif m.solver == "dpmv3":
            from . import dpmv3
            y = dpmv3.sample(self.v3, den, y, model.shape)
        else:
            opts = {}
            if m.order:
                opts["order"] = m.order
            if m.solver == "unipc":
                opts["variant"] = m.variant
            if m.solver == "cab":
                opts["gamma"] = m.gamma
                opts["flow_start"] = model.prior == "fm"     # official CAB scheduler for flow models
            if m.solver == "addim" and self.xvar is not None:
                opts["xvar"] = self.xvar
            if m.solver in ("addim", "cas"):
                opts["final_mean"] = bool(m.final_mean)
            if m.solver == "heun":
                opts["flow"] = model.prior == "fm"           # Heun in flow time t on the velocity (TorchCFM, SiT)
            if m.solver == "deis":
                opts.update(deis_options(model, m))
            if m.solver in ("ge", "ge2m"):
                opts.update(gauss=self.G, center=centers)
            if m.solver in ("ddim_eta", "cas"):
                rnd2 = StackedRandomGenerator(model.device, [int(s) + (1 << 31) for s in seeds])
                opts["noise"] = lambda k, j: (rnd if j == 0 else rnd2).randn(
                    [B, *model.shape], device=model.device).reshape(B, -1).to(torch.float64)
            if m.solver == "ddim_eta":
                opts["eta"] = m.eta
            if m.solver == "cas":
                opts.update(jvp=make_jvp(den, m.cas_jvp, model), shape=model.shape, block=m.cas_block,
                            first_step_var=m.cas_first_var)
            gc = solvers.GC(self.G, centers, final=m.gc_final, s_min=m.gc_s_min, rank=m.gc_rank, dirs=m.gc_dirs,
                            dirs_seed=m.gc_dirs_seed, history=m.gc_history) if m.gc else None
            if gc is not None and m.center == "alpha":
                den = center_from_first(den, gc, self.G.mean.to(torch.float64), self.alpha)
            y = solvers.run(m.solver, den, y, self.sig, gc=gc, **opts)
        nfe = (den.nfe_source if hasattr(den, "nfe_source") else den).nfe
        return y, labels, nfe
