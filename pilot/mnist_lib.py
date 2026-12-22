"""Shared code of the MNIST study: data, the U-Net and its three parameterisations, the metric FD-LeNet, the weak
denoisers of guidance, and the guided Euler sampler.

Flow-matching time as in the MNIST appendix: x_t = t x1 + (1 - t) x0, so t = 0 is noise, t = 1 is data and the noise
level of the paper is s = (1 - t) / t.  Images are zero-padded to 32 x 32 and scaled to [-1, 1].
"""
import gzip, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from thermal import Thermal

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "mnist_raw")    # the four *-ubyte.gz files of MNIST
RUNS = os.path.join(HERE, "runs", "mnist")              # networks, classifier, samples and results
CLF = os.path.join(RUNS, "lenet.pt")


# ------------------------------------------------------------------ data
def load_mnist(split):
    pre = "train" if split == "train" else "t10k"
    with gzip.open(os.path.join(DATA, f"{pre}-images-idx3-ubyte.gz"), "rb") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    with gzip.open(os.path.join(DATA, f"{pre}-labels-idx1-ubyte.gz"), "rb") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    x = F.pad(torch.from_numpy(x.copy()).float() / 127.5 - 1, (2, 2, 2, 2), value=-1.0)
    return x, torch.from_numpy(y.copy()).long()


# ------------------------------------------------------------------ network
def temb(t, dim):
    f = torch.exp(-math.log(1e4) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = 1000.0 * t[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    def __init__(s, i, o, td, drop):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(min(32, i // 4), i), nn.Conv2d(i, o, 3, padding=1)
        s.t = nn.Linear(td, o)
        s.n2, s.c2 = nn.GroupNorm(min(32, o // 4), o), nn.Conv2d(o, o, 3, padding=1)
        s.drop = nn.Dropout(drop)
        s.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x, e):
        h = s.c1(F.silu(s.n1(x))) + s.t(e)[:, :, None, None]
        h = s.c2(s.drop(F.silu(s.n2(h))))
        return h + s.skip(x)


class Attn(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.n, s.qkv, s.o = nn.GroupNorm(min(32, c // 4), c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)

    def forward(s, x):
        b, c, h, w = x.shape
        q, k, v = s.qkv(s.n(x)).reshape(b, 3, c, h * w).unbind(1)
        a = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(c), -1)
        return x + s.o((v @ a.transpose(1, 2)).reshape(b, c, h, w))


class UNet(nn.Module):
    """32 base channels give 2.24M parameters, 16 give 0.56M."""
    def __init__(s, ch, ch_in=1, mult=(1, 2, 2, 2), nres=2, attn=(1,), drop=0.1):
        super().__init__()
        td = ch * 4
        s.ch = ch
        s.te = nn.Sequential(nn.Linear(ch, td), nn.SiLU(), nn.Linear(td, td))
        s.inc = nn.Conv2d(ch_in, ch, 3, padding=1)
        s.down, chans, c = nn.ModuleList(), [ch], ch
        for li, m in enumerate(mult):
            for _ in range(nres):
                blk = nn.ModuleList([Res(c, ch * m, td, drop)]); c = ch * m
                if li in attn: blk.append(Attn(c))
                s.down.append(blk); chans.append(c)
            if li < len(mult) - 1:
                s.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)])); chans.append(c)
        s.mid = nn.ModuleList([Res(c, c, td, drop), Attn(c), Res(c, c, td, drop)])
        s.up = nn.ModuleList()
        for li, m in reversed(list(enumerate(mult))):
            for j in range(nres + 1):
                blk = nn.ModuleList([Res(c + chans.pop(), ch * m, td, drop)]); c = ch * m
                if li in attn: blk.append(Attn(c))
                if li > 0 and j == nres:
                    blk.append(nn.Upsample(scale_factor=2, mode="nearest")); blk.append(nn.Conv2d(c, c, 3, padding=1))
                s.up.append(blk)
        s.out = nn.Sequential(nn.GroupNorm(min(32, c // 4), c), nn.SiLU(), nn.Conv2d(c, ch_in, 3, padding=1))
        nn.init.zeros_(s.out[-1].weight); nn.init.zeros_(s.out[-1].bias)

    def forward(s, x, t):
        e = s.te(temb(t, s.ch))
        h = s.inc(x); hs = [h]
        for blk in s.down:
            for m in blk: h = m(h, e) if isinstance(m, Res) else m(h)
            hs.append(h)
        for m in s.mid: h = m(h, e) if isinstance(m, Res) else m(h)
        for blk in s.up:
            h = torch.cat([h, hs.pop()], 1)
            for m in blk: h = m(h, e) if isinstance(m, Res) else m(h)
        return s.out(h)


class Flow(nn.Module):
    """Velocity v(x, t) of the three models; F is the U-Net and 1 - t is clamped at 0.05 in the read-outs.

      v   : v = F(x, t)
      x   : v = (F(x, t) - x) / (1 - t)
      edm : v = (c - t) / (t (1 - t)) x + b / (1 - t) F(a x, t), the EDM preconditioning with sigma_data = 0.5
    """
    def __init__(self, net, param, sd=0.5, clamp=0.05):
        super().__init__(); self.net, self.param, self.sd, self.clamp = net, param, sd, clamp

    def forward(self, x, t):
        tt = t[:, None, None, None]
        if self.param == "v": return self.net(x, t)
        den = (1 - tt).clamp_min(self.clamp)
        if self.param == "x": return (self.net(x, t) - x) / den
        F_ = self.net(((1 - tt) ** 2 + tt ** 2 * self.sd ** 2).rsqrt() * x, t)
        sig2 = ((1 - tt) / tt) ** 2
        c = self.sd ** 2 / (self.sd ** 2 + sig2)
        b = ((1 - c) ** 2 * self.sd ** 2 + c ** 2 * sig2).sqrt()
        return (c - tt) / (tt * den) * x + b / den * F_


def model_path(name):
    return os.path.join(RUNS, name, "ckpt.pt")


def load_model(name, dev):
    ck = torch.load(model_path(name), map_location=dev, weights_only=True)
    m = Flow(UNet(ck["args"]["ch"]), ck["args"]["param"]).to(dev); m.load_state_dict(ck["ema"])
    return m.eval()


# ------------------------------------------------------------------ metric
class LeNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Flatten(), nn.Linear(128 * 16, 128), nn.ReLU())
        s.head = nn.Linear(128, 10)

    def forward(s, x):
        return s.head(s.f(x))


def load_classifier(dev):
    clf = LeNet().to(dev); clf.load_state_dict(torch.load(CLF, map_location=dev, weights_only=True))
    return clf.eval()


@torch.no_grad()
def feats(clf, x, dev, bs=1000):
    return torch.cat([clf.f(x[i:i + bs].to(dev)).double().cpu() for i in range(0, len(x), bs)])


def stats(f):
    mu = f.mean(0); fc = f - mu
    return mu, fc.T @ fc / (len(f) - 1)


def frechet(mu1, s1, mu2, s2):
    def sqrtm(a):
        w, v = torch.linalg.eigh((a + a.T) / 2)
        return (v * w.clamp_min(0).sqrt()) @ v.T
    r1 = sqrtm(s1)
    return (((mu1 - mu2) ** 2).sum() + torch.trace(s1) + torch.trace(s2) - 2 * torch.trace(sqrtm(r1 @ s2 @ r1))).item()


# ------------------------------------------------------------------ weak denoisers B(x, t) of guidance
def dct_matrix(n):
    k = torch.arange(n)[:, None].float(); i = torch.arange(n)[None].float()
    m = torch.cos(math.pi * (i + 0.5) * k / n) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m  # orthonormal DCT-II: X = m @ x


def gauss_denoiser(Xtr, dev, kind="gauss"):
    """D_G(x, t) = mu + U diag(lam / (lam + s^2)) U^T (x / t - mu), the denoiser of the Gaussian fitted to Xtr.
    kind "gauss": full covariance; "gauss_dct": covariance taken as diagonal in the 2-D DCT basis."""
    X = Xtr.double().to(dev); mu = X.mean(0, keepdim=True); Xc = X - mu
    if kind == "gauss":
        F_ = Xc.flatten(1); lam, U = torch.linalg.eigh(F_.T @ F_ / len(F_)); lam, U = lam.clamp_min(0).float(), U.float()
        def B(x, t):
            y = (x.flatten(1) / t - mu.flatten(1).float()) @ U; s2 = ((1 - t) / t) ** 2
            return mu.float() + ((y * lam / (lam + s2)) @ U.T).view_as(x)
        return B
    H, W = X.shape[-2:]; Dh, Dw = dct_matrix(H).double().to(dev), dct_matrix(W).double().to(dev)
    S = (Dh @ Xc @ Dw.T).pow(2).mean(0).float(); Dh, Dw, muf = Dh.float(), Dw.float(), mu.float()   # variance per coefficient
    def B(x, t):
        s2 = ((1 - t) / t) ** 2; Y = Dh @ (x / t - muf) @ Dw.T
        return muf + Dh.T @ (Y * S / (S + s2)) @ Dw
    return B


def weak_denoiser(kind, Xtr, dev, weak="v_weak"):
    """gauss, gauss_dct: Gaussian guidance; mean: guidance against the data mean; net: autoguidance."""
    if kind == "mean":
        mu = Xtr.mean(0, keepdim=True).to(dev)
        return lambda x, t: mu.expand_as(x)
    if kind == "net":
        mw = load_model(weak, dev)
        return lambda x, t: x + (1 - t) * mw(x, torch.full((len(x),), t, device=x.device))
    return gauss_denoiser(Xtr, dev, kind)


# ------------------------------------------------------------------ sampler
class Guard:
    """Thermal guard of thermal.py on a GPU, nothing on a CPU."""
    def __init__(self, a):
        self.th = Thermal(a.maxt, a.resume_t, duty=a.duty) if a.device == "cuda" else None

    def step(self, t0):
        if self.th is not None: torch.cuda.synchronize(); self.th.step(time.time() - t0, torch.cuda.synchronize)

    def close(self):
        if self.th is not None: self.th.close()


def device_args(p):
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--maxt", type=int, default=68); p.add_argument("--resume_t", type=int, default=63)
    p.add_argument("--duty", type=float, default=0.4)


def time_grid(nfe):
    return torch.linspace(1e-3, 1 - 1e-3, nfe + 1)


def weight(segs, t):
    for lo, hi, w in segs:
        if lo <= t <= hi: return w
    return 0.0


@torch.no_grad()
def euler(m, B, segs, x, nfe, guard):
    """Euler steps on dx/dt = v with the guided denoiser D + w(t) (D - B), where D = x + (1 - t) v."""
    ts = time_grid(nfe)
    for i in range(nfe):
        t0 = time.time(); t = float(ts[i]); h = float(ts[i + 1] - ts[i]); w = weight(segs, t)
        v = m(x, torch.full((len(x),), t, device=x.device))
        if w != 0:
            D = x + (1 - t) * v; v = (D + w * (D - B(x, t)) - x) / (1 - t)
        x = x + h * v
        guard.step(t0)
    return x.clamp(-1, 1)
