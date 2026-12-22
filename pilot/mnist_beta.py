"""The non-Gaussian part N = D - D_G of the MNIST denoisers.

  beta   : held-out signal fraction beta(t) = <x1 - D_G, N> / |N|^2 on 2000 noised test images, summed over images; the
           guidance weight with the smallest denoising error is w = beta - 1                -> runs/mnist/beta.json
  energy : E |N|^2 on noised test images and on the sampler's own states (50 Euler steps, 1000 samples, velocity model)
                                                                                            -> runs/mnist/energy.json
  python mnist_beta.py beta --models v edm x
  python mnist_beta.py energy --models v
"""
import argparse, json, os, time
import torch

import mnist_lib as ml

TS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


@torch.no_grad()
def signal_fraction(m, DG, Xte, dev, guard, nq=2000, bs=500):
    E = torch.randn(Xte[:nq].shape, generator=torch.Generator().manual_seed(1)); rows = []
    for t in TS:
        num = den = 0.0
        for j in range(0, nq, bs):
            x1 = Xte[j:j + bs].to(dev); xt = t * x1 + (1 - t) * E[j:j + bs].to(dev); t0 = time.time()
            D = xt + (1 - t) * m(xt, torch.full((len(xt),), t, device=dev)); guard.step(t0)
            N = D - DG(xt, t); den += float((N * N).sum()); num += float(((D - x1) * N).sum())
        rows.append(dict(t=t, beta=1 - num / den)); print(f"t={t:.2f}  beta {rows[-1]['beta']:.3f}", flush=True)
    return rows


@torch.no_grad()
def energy(m, DG, Xte, dev, guard, n=1000, bs=250, nfe=50):
    ts = ml.time_grid(nfe); gen, real = torch.zeros(nfe, dtype=torch.float64), torch.zeros(nfe, dtype=torch.float64)
    g = torch.Generator(device=dev).manual_seed(0); ge = torch.Generator().manual_seed(1)
    for b in range(0, n, bs):
        x = torch.randn(bs, 1, 32, 32, device=dev, generator=g)
        x1 = Xte[b:b + bs].to(dev); e = torch.randn(x1.shape, generator=ge).to(dev)
        for i in range(nfe):
            t0 = time.time(); t = float(ts[i]); h = float(ts[i + 1] - ts[i]); tt = torch.full((bs,), t, device=dev)
            v = m(x, tt); gen[i] += float((x + (1 - t) * v - DG(x, t)).pow(2).sum())
            xr = t * x1 + (1 - t) * e; real[i] += float((xr + (1 - t) * m(xr, tt) - DG(xr, t)).pow(2).sum())
            x = x + h * v; guard.step(t0)
    return [dict(t=float(ts[i]), real=float(real[i]) / n, sampler=float(gen[i]) / n) for i in range(nfe)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["beta", "energy"]); p.add_argument("--models", nargs="+", default=["v"])
    p.add_argument("--out", default=""); ml.device_args(p); a = p.parse_args(); dev = a.device
    torch.backends.cuda.matmul.allow_tf32 = False
    Xtr, Xte = ml.load_mnist("train")[0], ml.load_mnist("test")[0]; DG = ml.gauss_denoiser(Xtr, dev); guard = ml.Guard(a)
    try:
        f = signal_fraction if a.what == "beta" else energy; res = {}
        for name in a.models: print(name); res[name] = f(ml.load_model(name, dev), DG, Xte, dev, guard)
    finally:
        guard.close()
    json.dump(res, open(a.out or os.path.join(ml.RUNS, a.what + ".json"), "w"), indent=1)
