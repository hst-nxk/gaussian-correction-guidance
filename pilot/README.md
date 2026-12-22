# Small studies: pilot on a pretrained DDPM, Gaussian guidance on MNIST, and the toy problems

Scripts of the three appendices outside the main study: the toy problems with exact denoisers (`toy_gc.py`), the pilot
on the public CIFAR-10 DDPM of Ho et al. (2020) (`cifar_*.py`) and Gaussian guidance on MNIST (`mnist_*.py`). They do
not use the `gcgg` package. Paths are relative to this folder: inputs are in `../data/`, outputs go to `runs/` and
`figs/` (neither is committed).

## Inputs

```
../data/cifar10/plain_text/            train-00000-of-00001.parquet, test-00000-of-00001.parquet   (Hugging Face: uoft-cs/cifar10)
../data/ddpm-cifar10-32/               config.json, diffusion_pytorch_model.safetensors, scheduler_config.json   (google/ddpm-cifar10-32)
../data/fid/inception-2015-12-05.pt    TorchScript Inception-v3 of StyleGAN2-ADA
../data/mnist_raw/                     {train,t10k}-images-idx3-ubyte.gz, {train,t10k}-labels-idx1-ubyte.gz   (MNIST)
```

Requirements: those of the repository, plus scipy, pyarrow and matplotlib. `nvidia-smi` must be on the PATH, because
the thermal guard (`thermal.py`) does not run without a temperature reading. The Gaussian of the pilot is fitted to the
50,000 training images without flips; the main study adds the horizontal flips.

## Scripts

| Script | Purpose | Output |
|---|---|---|
| `toy_gc.py` | toy problems with exact denoisers: 8-D Gaussian and 2-D two-mode mixture (CPU, seconds) | stdout |
| `cifar_prep.py` | decode CIFAR-10; fit the Gaussian, full covariance and DCT x colour blocks (CPU) | `cifar_u8.npz`, `gauss.pt` in `../data/cifar10/` |
| `cifar_gg.py` | samplers: `--solver ddim, dpm2m, gc1, gc2, ge, ge2m`, `--basis full, dct`, guidance `--bad gauss, mean --sched lo:hi:w`, `--init std, gauss`; resumable | `runs/cifar/<stem>.json`, samples |
| `cifar_fid.py` | FID, improved precision and recall (k = 3), pixel std, against the 10k test images | adds to the json |
| `cifar_boot.py` | paired bootstrap of FID differences over image indices (CPU) | `runs/cifar/boot.json` |
| `cifar_spec.py` | variance of the samples per principal direction, and its Gaussian theory (CPU) | `runs/cifar/spectrum.json` |
| `make_figs_cifar.py` | figures of the spectrum and of the samples | `figs/` |
| `mnist_lib.py` | shared code: U-Net, velocity / EDM / x-prediction read-outs, FD-LeNet, weak denoisers, guided Euler sampler | |
| `mnist_train.py` | the three networks, the weak network of autoguidance (AG), and the LeNet classifier of the metric | `runs/mnist/<name>/ckpt.pt`, `lenet.pt` |
| `mnist_gg.py` | guided samples, FD-LeNet and pixel std: `--bad gauss, gauss_dct, mean, net`, `--sched "lo:hi:w;..."`; resumable | `runs/mnist/gg_*.json`, samples |
| `mnist_pr.py` | improved precision and recall (k = 3) in LeNet features (CPU) | adds to the json |
| `mnist_beta.py` | held-out signal fraction beta(t), and the non-Gaussian energy on the sampler's own states | `runs/mnist/beta.json`, `energy.json` |
| `make_figs_mnist.py` | figures of the MNIST appendix | `figs/` |

## Commands: toy problems and DDPM pilot

Defaults suit a laptop: micro-batches of 125, pause at 66 C, resume at 61 C, duty 0.35 and about nine minutes per call
(`--budget`). The same command continues an interrupted run. On a server, add
`--duty 1 --maxt 85 --resume_t 80 --budget 1e9 --mb 500`.

```bash
python toy_gc.py
python cifar_prep.py

# 10 NFE: every row shares the initial noise (seed 0)
G="python cifar_gg.py --out runs/cifar/s10.json --S 10"
$G --sched none                                                  # DDIM
$G --sched 0.1:0.7:0.1 0.1:0.7:0.25 0.1:0.7:0.5                  # DDIM + GG
$G --sched 0.1:0.7:0.1 --bad mean                                # DDIM + mean guidance
$G --sched none --solver gc1                                     # DDIM + GC
$G --sched none --solver ge                                      # GE
$G --sched none --solver ge2m                                    # GE-2M
$G --sched none --solver dpm2m                                   # DPM-Solver++(2M)
$G --sched none --solver gc2                                     # + GC
$G --sched none --solver gc2 --basis dct                         # + GC, DCT basis
$G --sched 0.1:0.7:0.1 0.1:0.7:0.2 --solver gc2                  # + GC + GG
$G --sched 0.1:0.7:0.1 --bad mean --solver gc2                   # + GC + mean guidance

# 5 NFE
G="python cifar_gg.py --out runs/cifar/s5.json --S 5"
$G --sched none --solver dpm2m
$G --sched none --solver gc2
$G --sched 0.1:0.7:0.1 --solver gc2
$G --sched 0.1:0.7:0.1 --solver gc2 --init gauss                 # start from the Gaussian marginal

# 20 NFE, 1000 samples
G="python cifar_gg.py --out runs/cifar/s20.json --S 20 --n 1000"
$G --sched none --solver dpm2m
$G --sched 0.1:0.7:0.1 --solver gc2

# metrics, bootstrap, spectrum, figures
for s in s5 s10 s20; do python cifar_fid.py --json runs/cifar/$s.json; done
python cifar_boot.py --reps 60
python cifar_spec.py
python make_figs_cifar.py
```

## Commands: MNIST

The networks are small (2.24M parameters, 3000 iterations), so each trains in minutes. No checkpoints are included.
A retrained network or classifier changes the absolute values of FD-LeNet, so compare configurations only within one
network and one classifier. Defaults suit a laptop (pause at 68 C, duty 0.4); on a server, add
`--duty 1 --maxt 85 --resume_t 80` to `mnist_train.py`, `mnist_gg.py` and `mnist_beta.py`.

```bash
python mnist_train.py --clf                                      # classifier of FD-LeNet (CPU)
for p in v edm x; do python mnist_train.py --param $p; done      # velocity, EDM and x-prediction networks
python mnist_train.py --param v --weak                           # weak network of AG

# first table: 50 Euler steps, initial noise of all rows from one generator
G="python mnist_gg.py --model v"
$G --sched "" "0.1:0.7:0.25" "0.1:0.7:0.5" "0.1:0.7:1" "0.1:1:0.25"         # no guidance, GG
$G --bad mean --sched "0.1:0.7:0.25" "0.1:0.7:0.5"                          # mean guidance
$G --bad net --sched "0.1:0.7:0.25" "0:1:0.5"                               # AG
$G --n 2000 --sched "" "0.1:0.7:0.25" "0:1:1"                               # 2000 samples
for m in edm x; do python mnist_gg.py --model $m --sched "" "0.1:0.7:0.25"; done

# second table: another noise seed, one seed per batch of 250, with precision and recall
G="python mnist_gg.py --model v --noise batch --seed 1 --out runs/mnist/gg_v_seed1.json"
$G --sched "" "0.1:0.7:0.25" "0:0.05:-0.9;0.05:0.1:-0.7;0.1:0.7:0.25"       # no guidance, GG, two-phase GG
$G --bad gauss_dct --sched "0.1:0.7:0.25"                                   # DCT-diagonal covariance
$G --bad mean --sched "0.1:0.7:0.25"
$G --bad net --sched "0.1:0.7:0.25"
$G --nfe 10 --sched "" "0.1:0.7:0.25"                                       # 10 Euler steps
python mnist_pr.py --json runs/mnist/gg_v_seed1.json

# signal fraction, non-Gaussian energy, figures
python mnist_beta.py beta --models v edm x
python mnist_beta.py energy --models v
python make_figs_mnist.py
```
