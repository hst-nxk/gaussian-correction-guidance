"""Guidance against closed-form and weak denoisers on MNIST: samples, FD-LeNet and pixel statistics.

  D_w = D + w(t) (D - B)       --bad gauss      denoiser of N(mu, Sigma) fitted to the training set (GG)
                               --bad gauss_dct  the same with Sigma diagonal in the 2-D DCT basis (GG)
                               --bad mean       the data mean
                               --bad net        a weak network (autoguidance), --weak NAME
Schedules: --sched "lo:hi:w;lo:hi:w" sets w on intervals of t and 0 elsewhere; "" runs without guidance.
Initial noise: --noise one    batches of 500, all drawn from one generator (first table of the appendix)
               --noise batch  batches of 250, batch j seeded with 1000 * seed + j (second table)
Samples are saved in parts of 500, and finished parts and configurations are skipped, so a run can be resumed.

  python mnist_gg.py --model v --sched "" "0.1:0.7:0.25"
"""
import argparse, json, os, time
import torch

import mnist_lib as ml

PART = 500


def parse_sched(s):
    return [tuple(map(float, part.split(":"))) for part in s.split(";") if part.strip()]


def config_key(bad, weak, sched, nfe, n, seed, noise):
    guided = any(w for _, _, w in parse_sched(sched))
    return (f"{bad + (':' + weak if bad == 'net' else '')} sched={sched} " if guided else "none ") + f"nfe={nfe} n={n} seed={seed} noise={noise}"


def part_files(out, key):
    d, stem = os.path.split(os.path.abspath(out)); n = int(key.split(" n=")[1].split()[0])
    fn = key.replace(" ", "_").replace(":", "-").replace(";", "+").replace("=", "")
    return [os.path.join(d, "samples", f"{stem.replace('.json', '')}__{fn}__part{k}.pt") for k in range((n + PART - 1) // PART)]


def initial_noise(n, seed, noise, dev):
    if noise == "one":
        g = torch.Generator(device=dev).manual_seed(seed); bs = 500
        return bs, torch.cat([torch.randn(bs, 1, 32, 32, device=dev, generator=g) for _ in range(0, n, bs)])[:n]
    bs = 250
    gens = [torch.Generator(device=dev).manual_seed(1000 * seed + j) for j in range((n + bs - 1) // bs)]
    return bs, torch.cat([torch.randn(bs, 1, 32, 32, device=dev, generator=g) for g in gens])[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="name of a trained network: v, edm, x")
    p.add_argument("--bad", default="gauss", choices=["gauss", "gauss_dct", "mean", "net"]); p.add_argument("--weak", default="v_weak")
    p.add_argument("--sched", nargs="+", default=[""], help="one or more schedules")
    p.add_argument("--n", type=int, default=1000); p.add_argument("--nfe", type=int, default=50); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", default="one", choices=["one", "batch"]); p.add_argument("--out", default="", help="default runs/mnist/gg_<model>.json")
    ml.device_args(p); a = p.parse_args(); dev = a.device; out = a.out or os.path.join(ml.RUNS, f"gg_{a.model}.json")
    torch.backends.cuda.matmul.allow_tf32 = False
    Xtr, Xte = ml.load_mnist("train")[0], ml.load_mnist("test")[0]
    m = ml.load_model(a.model, dev); B = ml.weak_denoiser(a.bad, Xtr, dev, a.weak)
    clf = ml.load_classifier(dev); ref = ml.stats(ml.feats(clf, Xte, dev))
    res = json.load(open(out)) if os.path.exists(out) else {}
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(out)), "samples"), exist_ok=True)
    bs, x0 = initial_noise(a.n, a.seed, a.noise, dev); guard = ml.Guard(a)
    try:
        for sc in a.sched:
            key = config_key(a.bad, a.weak, sc, a.nfe, a.n, a.seed, a.noise)
            if key in res: print("skip", key); continue
            files = part_files(out, key); start = time.time()
            for k, fp in enumerate(files):
                if os.path.exists(fp): continue
                part = x0[PART * k:PART * (k + 1)]
                xs = torch.cat([ml.euler(m, B, parse_sched(sc), x, a.nfe, guard) for x in part.split(bs)])
                torch.save(xs.half().cpu(), fp); print(f"  {key}: part {k} done ({time.time() - start:.0f}s)", flush=True)
            xs = torch.cat([torch.load(f, weights_only=True) for f in files]).float().to(dev)
            fd = ml.frechet(*ml.stats(ml.feats(clf, xs, dev)), *ref)
            res[key] = dict(fd=fd, pix_std=float(xs.std()), pix_mean=float(xs.mean()))
            print(f"{key:70s} FD {fd:7.2f}  std {float(xs.std()):.3f}", flush=True)
            json.dump(res, open(out, "w"), indent=1)
    finally:
        guard.close()


if __name__ == "__main__":
    main()
