"""Guided denoisers.  Every guidance used in the study has the form

    D^w(y, s) = D(y, s) + sum_k w_k [t in I_k] (D(y, s) - D_k(y, s)),     t = 1 / (1 + s),

with a weak denoiser D_k and an interval I_k in flow-matching time (all of [0, 1] by default):

  gg     Gaussian guidance (paper, Sec. 5): D_k = D_G, the Wiener denoiser of the Gaussian model (no network call)
  mean   mean guidance: D_k = the center (class or data mean)
  cfg    classifier-free guidance: D_k = the unconditional prediction (CFG scale = 1 + w; SiT guides the first
         three latent channels only, channels=3); with an interval it is the guidance-interval method
  auto   autoguidance: D_k = a smaller / less trained model (EDM2 scale = 1 + w)
  pag    perturbed-attention guidance: D_k = the same network with identity attention in selected blocks

GG with GC is the paper's method: GC (solvers.GC) always uses the plain Gaussian surrogate, whatever guidance is on.
`nfe` counts calls of the guided denoiser (one per solver evaluation); network forward passes are counted by the
models (rows).
"""
import torch


class Term:
    def __init__(self, kind, w, t_lo=0.0, t_hi=1.0, channels=None):
        if kind not in ("gg", "mean", "cfg", "auto", "pag"):
            raise ValueError(kind)
        self.kind, self.w, self.t_lo, self.t_hi, self.channels = kind, float(w), float(t_lo), float(t_hi), channels

    def active(self, t):
        return self.w != 0.0 and self.t_lo <= t <= self.t_hi

    def __repr__(self):
        ch = f", channels={self.channels}" if self.channels else ""
        return f"{self.kind}(w={self.w}, t in [{self.t_lo}, {self.t_hi}]{ch})"


def parse_interval(spec):
    """'0.1,0.7' -> (0.1, 0.7) in flow-matching time t = 1/(1+s); 'sigma:0.28,2.9' -> the t-interval of those
    noise levels."""
    if spec is None or spec == "":
        return 0.0, 1.0
    if spec.startswith("sigma:"):
        a, b = (float(v) for v in spec[6:].split(","))
        return 1.0 / (1.0 + max(a, b)), 1.0 / (1.0 + min(a, b))
    a, b = (float(v) for v in spec.split(","))
    return min(a, b), max(a, b)


class Guided:
    def __init__(self, model, labels=None, terms=(), G=None, centers=None, gnet=None):
        self.model, self.labels, self.terms = model, labels, list(terms)
        self.G, self.centers, self.gnet = G, centers, gnet
        self.nfe = 0
        # covariance-aware sampling differentiates the guided prediction with the weak terms held fixed (the
        # stop-gradient of the reference implementation); the weak terms are then evaluated on y.detach()
        self.stop_weak = False
        for term in self.terms:
            if term.kind == "gg" and G is None:
                raise ValueError("GG needs a Gaussian model")
            if term.kind == "mean" and centers is None:
                raise ValueError("mean guidance needs centers")
            if term.kind == "auto" and gnet is None:
                raise ValueError("autoguidance needs a guiding network (--gnet)")
            if term.kind == "cfg" and not model.supports_cfg:
                raise ValueError(f"{model.name} does not support CFG")
            if term.kind == "pag" and not model.supports_pag:
                raise ValueError(f"{model.name} does not support PAG")

    def __call__(self, y, s):
        self.nfe += 1
        t = 1.0 / (1.0 + float(s))
        act = [term for term in self.terms if term.active(t)]
        Du = None
        yw = y.detach() if self.stop_weak else y
        if any(term.kind == "cfg" for term in act) and not self.stop_weak:
            D, Du = self.model.denoise_cfg(y, s, self.labels)
        else:
            D = self.model.denoise(y, s, self.labels)
            if any(term.kind == "cfg" for term in act):
                Du = self.model.denoise(yw, s, self.labels, uncond=True)
        if not act:
            return D
        out = D.clone()
        for term in act:
            if term.kind == "gg":
                weak = self.G.denoise(yw, s, self.centers)
            elif term.kind == "mean":
                weak = self.centers.to(y.dtype)
            elif term.kind == "cfg":
                weak = Du
            elif term.kind == "auto":
                weak = self.gnet.denoise(yw, s, self.labels)
            else:
                weak = self.model.denoise(yw, s, self.labels, perturb=True)
            delta = term.w * (D - weak)
            if term.channels:
                B = y.shape[0]
                C = self.model.shape[0]
                mask = torch.zeros(C, dtype=delta.dtype, device=delta.device)
                mask[:term.channels] = 1
                delta = (delta.reshape(B, C, -1) * mask[None, :, None]).reshape(B, -1)
            out = out + delta
        return out
