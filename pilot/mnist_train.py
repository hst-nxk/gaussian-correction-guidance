"""Train the networks of the MNIST study (one GPU, minutes each) and the classifier behind FD-LeNet (CPU).

  python mnist_train.py --clf              # LeNet classifier                       -> runs/mnist/lenet.pt
  python mnist_train.py --param v          # velocity model                         -> runs/mnist/v/ckpt.pt
  python mnist_train.py --param edm        # EDM preconditioning                    -> runs/mnist/edm/ckpt.pt
  python mnist_train.py --param x          # x-prediction                           -> runs/mnist/x/ckpt.pt
  python mnist_train.py --param v --weak   # weak network of the AG baseline        -> runs/mnist/v_weak/ckpt.pt

All networks minimise the velocity loss with t uniform on [0.001, 0.999], Adam, batch size 64 and an EMA with decay 0.999.
  main networks : 32 base channels, 3000 iterations, gradient norm clipped at 1, EMA decay min(0.999, (1 + i) / (10 + i)),
                  and a linear warm-up to 2e-4 over 5000 iterations, so the learning rate ends at 1.2e-4
  weak network  : 16 base channels, 750 iterations, constant learning rate 2e-4 and EMA decay, no clipping
"""
import argparse, copy, os, time
import torch, torch.nn as nn, torch.nn.functional as F

import mnist_lib as ml


def train_clf(epochs=3):
    torch.manual_seed(0)
    x, y = ml.load_mnist("train"); xt, yt = ml.load_mnist("test")
    m = ml.LeNet(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(x)); m.train()
        for i in range(0, len(x), 256):
            j = perm[i:i + 256]
            xb = x[j] + 0.1 * torch.randn_like(x[j]) * (torch.rand(len(j), 1, 1, 1) < 0.5)  # mild noise robustness
            loss = F.cross_entropy(m(xb), y[j]); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            acc = sum((m(xt[i:i + 1000]).argmax(1) == yt[i:i + 1000]).sum().item() for i in range(0, len(xt), 1000)) / len(xt)
        print(f"epoch {ep + 1}: test accuracy {acc:.4f}", flush=True)
    os.makedirs(ml.RUNS, exist_ok=True); torch.save(m.state_dict(), ml.CLF)


def fm_loss(model, x1):
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), device=x1.device).clamp(1e-3, 1 - 1e-3); tt = t[:, None, None, None]
    xt = (1 - tt) * x0 + tt * x1
    return (model(xt, t) - (x1 - x0)).pow(2).flatten(1).mean(1).mean()


def train(a):
    ch, iters = (16, 750) if a.weak else (32, 3000)
    iters = a.iters or iters; name = a.name or a.param + ("_weak" if a.weak else "")
    torch.manual_seed(a.seed)
    x, y = ml.load_mnist("train")
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), 64, shuffle=True, drop_last=True)
    model = ml.Flow(ml.UNet(ch), a.param).to(a.device); ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    guard = ml.Guard(a); it, start = 0, time.time()
    try:
        while it < iters:
            for x1, _ in dl:
                t0 = time.time()
                loss = fm_loss(model, x1.to(a.device))
                opt.zero_grad(set_to_none=True); loss.backward()
                if not a.weak:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    for g in opt.param_groups: g["lr"] = 2e-4 * min(1.0, (it + 1) / 5000)
                opt.step()
                d = 0.999 if a.weak else min(0.999, (1 + it) / (10 + it))
                with torch.no_grad():
                    for pe, pp in zip(ema.parameters(), model.parameters()): pe.lerp_(pp, 1 - d)
                it += 1; guard.step(t0)
                if it % 250 == 0: print(f"it {it} loss {loss.item():.4f} ({time.time() - start:.0f}s)", flush=True)
                if it >= iters: break
    finally:
        guard.close()
    os.makedirs(os.path.dirname(ml.model_path(name)), exist_ok=True)
    torch.save({"ema": ema.state_dict(), "it": it, "args": {"param": a.param, "ch": ch, "seed": a.seed}}, ml.model_path(name))
    print("saved", ml.model_path(name))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clf", action="store_true"); p.add_argument("--param", default="v", choices=["v", "edm", "x"])
    p.add_argument("--weak", action="store_true"); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iters", type=int, default=0, help="0: the value of the paper"); p.add_argument("--name", default="")
    ml.device_args(p); a = p.parse_args()
    train_clf() if a.clf else train(a)
