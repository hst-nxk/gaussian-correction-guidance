"""Command-line options shared by the scripts (model, Gaussian model, method, guidance) and the loaders."""
import json
import os

import torch

from . import gaussian
from .guidance import Term, parse_interval
from .models import load_model
from .sampling import Method


# grids selectable by number on EDM models: 0 the solver's default, 1 uniform logSNR, 2 the flow grid
# sigma = (1 - t) / t uniform in t from 1 / (1 + 80) to 1, whose last step goes from about 0.25 to 0 (EDM's s_max = 80),
# and the two choices of the DDIM paper (Song et al. 2021, App. D.2) in VP time: 3 quadratic (used there on CIFAR-10)
# and 4 linear (used there on the other datasets)
GRID_CHOICES = {0: "", 1: "logsnr", 2: "uniform_t:t_min=0.012345679012345678", 3: "vp_time:vp_rho=2",
                4: "vp_time:vp_rho=1"}


def add_model_args(p):
    g = p.add_argument_group("model")
    g.add_argument("--model", required=True, help="see gcgg/models/__init__.py")
    g.add_argument("--ckpt-dir", default="ckpt")
    g.add_argument("--third-party", default="third_party")
    g.add_argument("--precision", default=None, choices=[None, "fp32", "bf16", "fp16"],
                   help="network precision of SiT / DDPM (default: bf16 for SiT, fp16 for DDPM)")
    g.add_argument("--vae", default="mse", choices=["mse", "ema"], help="SD VAE of SiT (AREX used mse)")
    g.add_argument("--vae-path", default=None, help="local diffusers directory of the VAE")
    g.add_argument("--pag-layers", default="13", help="SiT blocks perturbed by PAG (comma list)")
    g.add_argument("--pag-blocks", default="8x8", help="EDM2 blocks perturbed by PAG (substrings of block names)")
    g.add_argument("--gnet", default=None, help="guiding model of autoguidance (a model name)")
    g.add_argument("--labels", default="balanced", help="balanced (seed %% K) | random (EDM2 convention) | <class>")
    g.add_argument("--prompts", default="data/sana/mjhq", help="prompt set of SANA (a directory of scripts/sana_text.py)")


def add_gauss_args(p):
    g = p.add_argument_group("Gaussian model")
    g.add_argument("--stats", default=None, help="statistics file of scripts/fit_gaussian.py")
    g.add_argument("--gauss", default="full", choices=["full", "lowrank", "diag", "iso", "dct"])
    g.add_argument("--rank", type=int, default=None, help="rank of the low-rank model")
    g.add_argument("--gauss-cond", default="auto", choices=["auto", "yes", "no"],
                   help="class means + within-class covariance (auto: for class-conditional models if available)")
    g.add_argument("--center", default="auto", choices=["auto", "mean", "class", "cfg", "alpha"],
                   help="center of the surrogate and of GG: class mean if available (auto), data mean, class mean, "
                        "the CFG-extrapolated mean mu_c + w (mu_c - mu), or (GC only) AREX-C's center m1 + alpha "
                        "(D(y_0, s_0) - m1) from the solver's own first evaluation, with the alpha of --profile")


def add_method_args(p, nfe_required=True):
    g = p.add_argument_group("method")
    g.add_argument("--solver", default="dpmpp2m",
                   help="ddim dpmpp2m dpmpp3m unipc deis ipndm heun cab addim ge ge2m ddim_eta cas arex sadrift dpmv3")
    g.add_argument("--sadrift-strength", type=float, default=0.75, help="SADrift drift strength in [0, 1)")
    g.add_argument("--sadrift-ou", action="store_true", help="SADrift with its optional calibrated OU variant")
    g.add_argument("--gc", action="store_true", help="Gaussian correction")
    g.add_argument("--gc-final", action="store_true", help="also correct the final step to s = 0 (ablation)")
    g.add_argument("--gc-s-min", type=float, default=0.0, help="GC only on steps ending at s >= this (ablation)")
    g.add_argument("--gc-rank", type=float, default=0.0,
                   help="GC only on the leading eigen-directions: a count, or a fraction if < 1 (0 = all)")
    g.add_argument("--gc-dirs", default="top", choices=["top", "bottom", "random"],
                   help="ablation: the --gc-rank directions that GC corrects (top = the leading ones, the method)")
    g.add_argument("--gc-dirs-seed", type=int, default=0, help="seed of --gc-dirs random")
    g.add_argument("--gc-history", default="surrogate", choices=["surrogate", "actual"],
                   help="ablation: the Gaussian solver's history (surrogate = the method; actual = the actual states)")
    g.add_argument("--nfe", type=int, required=nfe_required, default=None)
    g.add_argument("--grid", default="", help="schedules.make spec, e.g. edm, logsnr, uniform_t, quad, cab_edm, "
                                              "'hurault:c=0.006,beta=7', list:<json>; default: the model's grid")
    g.add_argument("--grid-choice", type=int, default=0, choices=sorted(GRID_CHOICES),
                   help="grid by number, for held-out selection (select_rho.py --param grid_choice): "
                        + ", ".join(f"{k} = {v or 'default'}" for k, v in sorted(GRID_CHOICES.items())))
    g.add_argument("--grid-end", default="auto", choices=["auto", "zero", "smin"],
                   help="end of the grid (schedules.py): auto = the solver's convention (sampling.grid_spec)")
    g.add_argument("--timesteps", default="auto", choices=["auto", "int", "float"],
                   help="network timesteps of SANA: the pipeline's truncated integers (its solvers) or 1000 sigma (AREX)")
    g.add_argument("--order", type=int, default=0,
                   help="order of a multistep solver = nodes of its quadrature, 0 = default (DEIS 3 = tAB2, 4 = tAB3)")
    g.add_argument("--variant", default="bh2", choices=["bh1", "bh2"])
    g.add_argument("--gamma", type=float, default=0.9, help="CAB defect-correction weight")
    g.add_argument("--eta", type=float, default=1.0, help="DDIM-eta")
    g.add_argument("--prior", default="model", choices=["model", "gauss"])
    g.add_argument("--teleport", type=float, default=0.0, help="noise level reached by the exact Gaussian flow")
    g.add_argument("--addim-xvar", default="", help="json of calibrate_addim.py (default: analytic x_var)")
    g.add_argument("--cas-block", type=int, default=8, help="CAS ConvDCT block size")
    g.add_argument("--cas-first-var", type=float, default=0.1,
                   help="CAS fixed variance of the first step (the reference default; 0 = Tweedie estimate there too)")
    g.add_argument("--cas-jvp", default="auto", choices=["auto", "autograd", "fd"])
    g.add_argument("--deis-time", default="auto", choices=["auto", "vp", "flow", "s"],
                   help="DEIS: time of the Lagrange basis (vp = tAB on EDM models, flow on flow models, s = rho-AB)")
    g.add_argument("--final-mean", action="store_true",
                   help="aDDIM / CAS: plain DDIM (posterior mean) at the last step instead of the paper's update")
    g.add_argument("--arex-scheme", default="ab2", choices=["one", "ab2", "ab3"])
    g.add_argument("--arex-rho", type=float, default=0.2)
    g.add_argument("--arex-rho-from", default="", help="json of select_rho.py: the rho selected for this NFE")
    g.add_argument("--select-from", default="", help="json of select_rho.py --param P: sets option P to the value "
                                                     "selected for this NFE (teleport, cas_first_var, ...)")
    g.add_argument("--arex-center", default="fixed", choices=["fixed", "alpha"])
    g.add_argument("--profile", default="", help="file of measure_profile.py: residual profile (and alpha for AREX-C)")
    g.add_argument("--arex-no-phi", action="store_true", help="AREX without the profile weights (alpha still read)")
    h = p.add_argument_group("guidance (weights w: D + w (D - D_weak); scales: 1 + w)")
    h.add_argument("--gg", type=float, default=0.0, help="Gaussian guidance weight")
    h.add_argument("--gg-interval", default="", help="t_lo,t_hi in flow-matching time t = 1/(1+s), or sigma:lo,hi")
    h.add_argument("--mg", type=float, default=0.0, help="mean guidance weight")
    h.add_argument("--mg-interval", default="")
    h.add_argument("--cfg", type=float, default=1.0, help="CFG scale (SiT convention; 1 = off)")
    h.add_argument("--cfg-interval", default="")
    h.add_argument("--cfg-interval-preset", type=int, default=0, choices=[0] + sorted(CFG_INTERVAL_PRESETS),
                   help="a published guidance interval (cli.CFG_INTERVAL_PRESETS); overrides --cfg-interval")
    h.add_argument("--cfg-channels", type=int, default=3, help="guided latent channels (SiT: 3; 0 = all)")
    h.add_argument("--autog", type=float, default=1.0, help="autoguidance scale (EDM2 convention; 1 = off)")
    h.add_argument("--autog-interval", default="")
    h.add_argument("--pag", type=float, default=0.0, help="PAG weight")
    h.add_argument("--pag-interval", default="")


# Guidance intervals of Kynkaenniemi et al. (2024), Table 1, as noise levels sigma in (lo, hi] (for a flow model
# sigma = (1 - t) / t, the same signal-to-noise ratio), selected jointly with the CFG weight on held-out seeds
# (--cfg-interval-preset k; 0 = --cfg-interval as given).  The authors grid-searched the interval for each model.
CFG_INTERVAL_PRESETS = {
    1: "sigma:0.34,1.02",   # DiT-XL/2 (250-step iDDPM), best FID, w = 2.5
    2: "sigma:0.19,1.61",   # EDM2-XXL, best FID, w = 2.0
    3: "sigma:0.28,2.90",   # EDM2-S, best FID, w = 2.1
    4: "sigma:0.60,5.00",   # EDM2-S / XXL, best FD_DINOv2
    5: "sigma:0.45,1.23",   # DiT-XL/2, best FD_DINOv2, w = 4.0
}


def set_option(a, name, v):
    """Set a selectable option from its numeric value (select_rho.py): UniPC's variant is 1 (bh1) or 2 (bh2), the
    CFG interval a key of CFG_INTERVAL_PRESETS, boolean options are 0 / 1, the solver order is an integer."""
    if name == "variant":
        a.variant = {1: "bh1", 2: "bh2"}[int(round(float(v)))]
    elif name == "grid_choice":
        a.grid_choice = int(round(float(v)))
    elif name == "cfg_interval_preset":
        a.cfg_interval_preset = int(round(float(v)))
    elif name == "order":
        a.order = int(round(float(v)))
    else:
        setattr(a, name, float(v))


def method_from_args(a):
    if getattr(a, "select_from", ""):
        with open(a.select_from) as f:
            sel = json.load(f)
        if str(a.nfe) not in sel["best"]:
            raise ValueError(f"{a.select_from} has no selection for NFE {a.nfe}")
        best = sel["best"][str(a.nfe)]
        params = sel["param"].split(",")
        best = best if isinstance(best, list) else [best]
        if len(best) != len(params):
            raise ValueError(f"{a.select_from}: {len(params)} parameters but {len(best)} values")
        for name, v in zip(params, best):
            set_option(a, name, v)
    if getattr(a, "cfg_interval_preset", 0):
        a.cfg_interval = CFG_INTERVAL_PRESETS[int(a.cfg_interval_preset)]
    terms = []
    if a.gg:
        terms.append(Term("gg", a.gg, *parse_interval(a.gg_interval)))
    if a.mg:
        terms.append(Term("mean", a.mg, *parse_interval(a.mg_interval)))
    if a.cfg != 1.0:
        terms.append(Term("cfg", a.cfg - 1.0, *parse_interval(a.cfg_interval), channels=a.cfg_channels or None))
    if a.autog != 1.0:
        terms.append(Term("auto", a.autog - 1.0, *parse_interval(a.autog_interval)))
    if a.pag:
        terms.append(Term("pag", a.pag, *parse_interval(a.pag_interval)))
    rho = a.arex_rho
    if a.arex_rho_from:
        with open(a.arex_rho_from) as f:
            sel = json.load(f)
        if str(a.nfe) not in sel["rho"]:
            raise ValueError(f"{a.arex_rho_from} has no rho for NFE {a.nfe}")
        rho = float(sel["rho"][str(a.nfe)])
    # gc_rank < 0 is the "no GC" candidate of the held-out rank selection (GC-R with R = 0)
    gc_off = bool(a.gc_rank) and a.gc_rank < 0
    return Method(solver=a.solver, gc=a.gc and not gc_off, gc_final=a.gc_final, gc_s_min=a.gc_s_min,
                  gc_rank=0.0 if gc_off else a.gc_rank, gc_dirs=a.gc_dirs, gc_dirs_seed=a.gc_dirs_seed, gc_history=a.gc_history, nfe=a.nfe, grid=GRID_CHOICES[int(getattr(a, "grid_choice", 0) or 0)] or a.grid, order=a.order, variant=a.variant, gamma=a.gamma,
                  eta=a.eta, prior=a.prior, teleport=a.teleport, center=a.center, arex_scheme=a.arex_scheme,
                  arex_rho=rho, arex_center=a.arex_center, addim_xvar=a.addim_xvar, cas_block=a.cas_block,
                  cas_first_var=a.cas_first_var, cas_jvp=a.cas_jvp, final_mean=bool(a.final_mean), grid_end=a.grid_end, deis_time=a.deis_time,
                  sadrift_strength=a.sadrift_strength, sadrift_ou=bool(a.sadrift_ou), timesteps=a.timesteps, terms=terms)


def load_from_args(a, device):
    """(model, G, gnet, profile, alpha) for the parsed options."""
    kw = {"precision": a.precision, "vae": a.vae, "vae_path": a.vae_path,
          "pag_layers": [int(v) for v in a.pag_layers.split(",") if v != ""],
          "pag_blocks": tuple(v for v in a.pag_blocks.split(",") if v), "prompts": a.prompts}
    model = load_model(a.model, a.ckpt_dir, a.third_party, device, **kw)
    gnet = load_model(a.gnet, a.ckpt_dir, a.third_party, device, **kw) if a.gnet else None
    G = None
    if a.stats:
        st = gaussian.load_stats(a.stats)
        cond = {"yes": True, "no": False}.get(a.gauss_cond, bool(model.num_classes) and st.get("within") is not None)
        G = gaussian.build(st, kind=a.gauss, cond=cond, rank=a.rank, device=device)
        if tuple(st["shape"]) != tuple(model.shape):
            raise ValueError(f"statistics of shape {st['shape']} do not match the model's {model.shape}")
        del st
    profile, alpha = None, None
    if getattr(a, "profile", ""):
        profile = torch.load(a.profile, map_location="cpu", weights_only=False)
        alpha = profile.get("alpha")
        if getattr(a, "arex_no_phi", False):
            profile = None
        for k in ("gauss", "rank", "cond"):
            if profile is None:
                break
            want = {"gauss": a.gauss, "rank": a.rank, "cond": None if G is None else G.class_means is not None}[k]
            if k in profile and profile[k] != want:
                print(f"warning: the profile was measured with {k}={profile[k]}, now {k}={want}", flush=True)
    return model, G, gnet, profile, alpha


def gauss_desc(a, G):
    if G is None:
        return None
    return {"stats": os.path.basename(a.stats), "kind": a.gauss, "rank": a.rank,
            "cond": G.class_means is not None, "center": a.center}
