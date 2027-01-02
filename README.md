# gcgg: Gaussian correction and Gaussian guidance for few-step diffusion and flow sampling

This project develops two training-free methods for few-step sampling with pretrained diffusion and flow models. The
repository holds the methods, the baselines and the scripts of all experiments.

**Gaussian correction (GC)** splits the denoiser into the Wiener denoiser of a Gaussian fitted to the data and a
remainder, `D = D_G + N`. It propagates the Gaussian part with its exact flow and integrates only the remainder
with the base solver's weights (Algorithm 1). **GC-R** applies the correction only on the R leading principal
directions (`--gc-rank`); R/d is selected from {0, 0.01, 0.03, 0.1, 0.3, 1} by FID on held-out seeds, where R = 0
is the base solver. **Gaussian guidance (GG)** guides against `D_G`: `D + w (D - D_G)` on an interval of noise
levels. Both work with any pretrained diffusion or flow model and any linear multistep or Runge-Kutta solver, and
need no training: the Gaussian is one pass over the training images and one eigendecomposition.

```
gcgg/            the package
  gaussian.py    Gaussian models: full, low-rank (+ isotropic tail), diagonal, isotropic, DCT x colour (stationary)
  solvers.py     DDIM, DPM-Solver++(2M/3M), UniPC, DEIS, iPNDM, Heun, CAB, aDDIM, GE, DDIM-eta, CAS; GC for all
  arex.py        AREX (Lin et al., 2026), ported from the official code (residual profile, AREX-C)
  sadrift.py     SADrift (Li et al., NeurIPS 2026) on SiT-XL/2 through the authors' released sampler
  dpmv3.py       DPM-Solver-v3 (Zheng et al., 2023) through the official sampler and statistics, also after teleportation
  guidance.py    GG, mean guidance, CFG (with interval), autoguidance, PAG
  models/        EDM, EDM2, SiT-XL/2, TorchCFM, DDPM (diffusers), SANA (diffusers); one denoiser interface D(y, s)
  metrics.py     FID / IS (Inception TorchScript), FD_DINOv2, precision / recall, FID of the SANA toolkit
  sampling.py    one method configuration -> samples; runner.py: rank files with feature statistics
scripts/         sample, evaluate, fit_gaussian, make_ref_stats, measure_profile, select_rho (held-out selection),
                 calibrate_addim, optimize_schedule, run_dpmv3, self_sample, traj_error (integration error),
                 remainder_spectrum (per-step remainder diagnostic), gmm_gc_error / gmm_gc_smin (exact mixtures),
                 collect_results, collect_traj, compare_published, run_queue; for SANA: sana_text (text embeddings),
                 sana_check (against the released pipeline), sana_refs (MJHQ-30K statistics), sana_profile
protocol/        the study as job lists (see below)
pilot/           self-contained scripts of the DDPM pilot, the MNIST study and the toy problems (own README)
tests/           CPU tests (exactness of GC, convergence orders, equivalence with official implementations)
```

## Setup

```bash
# Python >= 3.9.  First a CUDA build of PyTorch that matches the driver (developed with 2.5.1+cu121):
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt    # does not touch torch; pins diffusers < 0.36, huggingface_hub < 1.0
bash setup_third_party.sh          # EDM, EDM2, SiT, TorchCFM 1.0.4, DPM-Solver-v3, official baselines, at pinned commits
bash download_checkpoints.sh       # [all|cifar|img64|sit|sana]: checkpoints into ckpt/, references into refs/
python -m pytest -q tests          # CPU, a few minutes
```

Manual steps:

* **DPM-Solver-v3** needs the authors' empirical model statistics. Download the folder
  `edm-cifar10-32x32-uncond-vp` from [their Google Drive](https://drive.google.com/drive/folders/1sWq-htX9c3Xdajmo1BG-QvkbaeVtJqaq)
  into `third_party/DPM-Solver-v3/codebases/edm/statistics/`. Without it the DPM-Solver-v3 runs are skipped.
* **ImageNet** (ImageNet-64 and SiT): the training images in class folders (`n01440764/...`), passed as
  `IMAGENET=/path/to/train`. Images are center-cropped and resized as in ADM / EDM2. Alternatively, the 40 train
  shards (17.6 GB) of the Hugging Face dataset `benjamin-paine/imagenet-1k-256x256` (ImageNet terms of access apply),
  passed as `IMAGENET_SRC='parquet:/path/data/train-*.parquet@1281167'` (needs `pyarrow`); ImageNet-64 is then
  obtained from the 256x256 images with the same center_crop_arr.
* **No internet on the GPU nodes**: pre-fetch the DINOv2 detector and the SD-VAE once:
  ```bash
  python -c "import torch; torch.hub.load('facebookresearch/dinov2:main', 'dinov2_vitl14', trust_repo=True)"
  python -c "from diffusers.models import AutoencoderKL; AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse')"
  ```
  CIFAR-10 is downloaded by torchvision into `data/` (`DATA=...` to change).

## Running the study

Each protocol script writes a job file (one line per run and seed set: `sample.py`, then `evaluate.py`) and runs
it with `scripts/run_queue.py`, one job per GPU at a time. All scripts skip finished work, so they can be rerun
after an interruption. Logs are in `logs/`, runs in `runs/<study>/`, tables in `results/`.

```bash
export IMAGENET=/data/imagenet/train
# 1) pipeline check (NFE 5 and 10, one seed set of 10k samples, 2.5k held-out samples): a few GPU-hours
QUICK=1 bash protocol/00_prepare_cifar10.sh && QUICK=1 bash protocol/10_cifar10.sh
# 2) our ports against published numbers (CIFAR-10, 50k samples; about 8 GPU-hours)
bash protocol/05_reproduce_cifar10.sh    # EDM: DPM-Solver-v3 Tab. 1, diff-sampler -> results/reproduce_cifar10_vs_published_full.md
bash protocol/06_reproduce_icfm.sh       # I-CFM: AREX Tab. 1 (AREX, CAB, Euler, ...) -> results/reproduce_icfm_vs_published_full.md
# 3) full study, in tiers (each tier leaves complete tables)
# tier 1: CIFAR-10 main tables (one 50k seed set, NFE 4-10)
bash protocol/00_prepare_cifar10.sh && bash protocol/10_cifar10.sh && bash protocol/15_traj_cifar10.sh
# (15: integration error against DPM-Solver++(3M) at 500 NFE, 2000 seeds, every solver with and without GC)
# tier 2: ImageNet-64 and SiT-XL/2 (five solvers alone, with GC and with GC-R, the baselines, guidance)
bash protocol/01_prepare_imagenet64.sh && bash protocol/20_imagenet64.sh
bash protocol/02_prepare_sit256.sh     && bash protocol/30_sit256.sh
# (02 first runs 03_gc_rank_off.sh: GC-R selections made before the no-GC candidate R = 0 existed gain it, and the
#  runs whose selection changed are sampled again; SKIP_GC_OFF=1 skips this)
# tier 3: CIFAR-10 at 15 and 20 NFE and two more seed sets for the key rows; ablations (10k samples); GMMs (CPU)
bash protocol/40_extend.sh && bash protocol/50_ablations.sh && bash protocol/60_gmm.sh
# follow-up (after 20 and 30): GC-R with the time restriction gc_s_min selected jointly with the rank on ImageNet-64,
# and base UniPC with the variant B(h) = h on SiT-XL/2 (results/gc_smin_selected_<TAG>.txt)
bash protocol/45_followup.sh
# control experiments on CIFAR-10: converged-ODE FID, a second held-out draw for the GC-R selection, UniPC with a
# fixed variant (results/gc_rank_draw2_<TAG>.txt, results/cifar10_review_<TAG>.csv, results/cifar10_unipcfix_<TAG>.csv)
bash protocol/46_review.sh
# SADrift (NeurIPS 2026) on SiT-XL/2 through the authors' released sampler (needs setup_third_party.sh), with its
# strength selected on held-out seeds, plus checks against its release (results/sadrift_selected_<TAG>.txt)
bash protocol/47_sadrift.sh
# SADrift strengths 0.95 and 0.99 (47 selected its largest candidate, 0.9, everywhere): extended copies of the 47
# selections, 50k runs only where the selected strength changes (results/sadrift_ext_selected_<TAG>.txt)
bash protocol/48_sadrift_ext.sh
# per-step spectral diagnostic of the non-Gaussian remainder D_theta - D_G along DPM-Solver++(2M) on CIFAR-10 and
# ImageNet-64 (runs/<TAG>/remainder/*.json; scripts/remainder_spectrum.py); about 15 min
bash protocol/55_remainder.sh
# design ablations (10k samples): GC-R on the leading vs trailing vs random directions, GC with the surrogate vs the
# actual history (with scripts/gc_history_order.py and gc_history_scalar.py: convergence orders on exact mixtures
# and on a closed-form scalar problem, CPU), and the Gaussian
# reference of GG (mean, isotropic, diagonal, DCT, full); about 2 h
bash protocol/56_gc_ablations.sh
# per-direction gain of GC in the local error, G_b = sum over a bin of d_i (2 e_i - d_i), along a fine reference
# solve of DPM-Solver++(2M) on CIFAR-10 and ImageNet-64 (runs/<TAG>/local_gain/*.json; scripts/local_gain.py); ~2 h
bash protocol/57_local_gain.sh
# two further 50k seed sets for the headline rows on SiT-XL/2 (UniPC +- GC-R, AREX-C, CFG with an interval +- GC) and
# ImageNet-64 at 10 NFE (UniPC, DPM-Solver++(3M), iPNDM +- GC-R, AREX-AB2, CAB); SEED_PARTS=sit for SiT only
bash protocol/58_seeds_large.sh
# end-to-end latency and peak memory at batch sizes 1, 16 and 250 on ImageNet-64 and SiT-XL/2 (scripts/latency.py)
bash protocol/59_latency.sh
# guidance weight sweeps on 10k seeds: GG (alone and with GC-R / GC) at 10 NFE against PAG and autoguidance on
# ImageNet-64 and CFG with and without an interval on SiT at 5 NFE, i.e. at equal network evaluations; about 4-5 h
bash protocol/61_guidance_curves.sh
# AREX-AB3 where the scripts above run only AREX-AB2: class-conditional CIFAR-10 and SiT-XL/2 with and without CFG, same
# protocol, rho selected for AB3 (results/arex_ab3_selected_<TAG>.txt); also SiT at 4 and 8 NFE against the FIDs
# published for AREX-C-AB3; about 16 h
bash protocol/62_arex_ab3.sh
# UniPC alone and with GC-R on SiT-XL/2 with CFG 1.5 at 4 and 8 NFE, the budgets of the SiT table of the AREX paper, to
# stand beside its published FIDs (AREX-C, DPM-Solver-v3, CAB, STORK-4, A-FloPS); after 62; about 3.5 h
bash protocol/63_sit_nfe48.sh
# settings kept at one value above, on the held-out seeds and then with 50k samples where the choice changes: the time
# steps of AREX and of the multistep solvers (alone and with GC-R) on the EDM models, teleportation with UniPC, iPNDM and
# DPM-Solver-v3, order 2 or 3 of CAB, DEIS with four nodes (tAB3), and UniPC of order 2 on SiT with CFG; part by part,
# 46 to 95 h (results/baseline_settings_<TAG>.txt, with the published values beside ours)
bash protocol/64_baseline_settings.sh
# text-to-image: SANA-0.6B at 512 x 512 with CFG 4.5 on MJHQ-30K, in the setting of the AREX paper (selections on the
# first 1,000 prompts, FID on the other 29,000): DPM-Solver++(2M) and UniPC alone, with GC-R and with GC, AREX-C-AB2 and
# AB3, at 4 to 10 NFE.  Needs download_checkpoints.sh sana (12.6 GB); starts with a check against the released pipeline
# and a rehearsal on small numbers; estimated 2.5 to 3 days (results/sana_<TAG>.md, results/sana_vs_published_<TAG>.md)
bash protocol/65_sana.sh
# DDIM on the EDM models of CIFAR-10, where GC raises its FID on the default steps: the steps are selected on the
# held-out seeds among five kinds (rho = 7, logSNR, flow time, and the quadratic and linear steps of the DDIM paper),
# for DDIM alone, with GC-R and with full GC; full GC with the other solvers also runs on its own selected steps.  After
# 64; about 11 h (results/ddim_steps_<TAG>.md: every solver alone, with GC and with GC-R, default and selected steps)
bash protocol/66_ddim_steps.sh
```

Settings (environment variables, see `protocol/lib.sh`): `NFES` (main budgets, default `4 5 6 8 10`), `NFES_HIGH`
(`15 20`, tier 3), `SEEDSETS` (`0`: one set of `NSAMP=50000` seeds shared by all methods), `SEEDSETS_EXTRA`
(`1 2`, tier 3: mean and standard deviation over three sets for the key rows), `SEEDSETS_LARGE` (`0` for ImageNet-64
and SiT), `LARGE_SOLVERS` (`dpmpp2m dpmpp3m unipc deis ipndm` on ImageNet-64 and SiT), `GC_RANKS` (GC-R candidates R/d:
`-1,0.01,0.03,0.1,0.3,0`, where -1 is no GC and 0 all directions), `ABL_NSAMP` (`10000` for ablations),
`GPUS`, `BATCH`, `METRICS`, `DRY=1` (write the job files only), `QUICK=1`, `ANFES` (ablation budgets, `5 10`).

Job counts of the full study (`DRY=1`): CIFAR-10 340 (tier 1) + 184 (tier 3), ImageNet-64 156, SiT 155, ablations
84. In samples times NFE, tier 1 on CIFAR-10 is about 112k thousand; at the rate of the QUICK run on one RTX 4090
(about 1.6 s per thousand samples and NFE, sampling and metrics) it takes about 2 days, its preparation about one.

### What the protocol runs

| | models | Gaussian model of GC |
|---|---|---|
| CIFAR-10 | EDM uncond-VP and cond-VP, TorchCFM I-CFM and OT-CFM | full covariance (d = 3072) |
| ImageNet-64 | EDM2-S (FID preset), EDM2-S + XS autoguidance (FID preset) | class means, within-class full covariance (d = 12288) |
| ImageNet-256 | SiT-XL/2 on SD-VAE latents, without guidance and with CFG 1.5 | class means, within-class full covariance (d = 4096) |
| MJHQ-30K | SANA-0.6B, text-to-image at 512 x 512 on DC-AE latents, CFG 4.5 | center from the first evaluation, within-prompt full covariance of self-samples (d = 8192) |

* **Solvers**, alone, with full GC and with GC-R: DDIM, DPM-Solver++(2M), (3M), UniPC (order 3, bh1 or bh2 selected on
  held-out seeds), DEIS (tAB2) and iPNDM (order 4) at 4, 5, 6, 8, 10 NFE on CIFAR-10 (15 and 20 NFE for the main
  solvers), Heun without GC-R, and DPM-Solver++(2M), (3M), UniPC, DEIS and iPNDM at 5 and 10 NFE on ImageNet-64
  and SiT, on the time steps of their authors' EDM experiments (see "Time steps" below; uniform in t from 1e-3 for
  flow models).
* **Baselines**: AREX-AB2/AB3 with the residual profile and rho selected on held-out seeds (AREX-C with CFG), CAB,
  DPM-Solver-v3 (official code and statistics, EDM uncond-VP), aDDIM (calibrated x_var), covariance-aware sampling
  (CAS), analytical teleportation (level selected on held-out seeds), Gaussian-optimised time steps, and SADrift on SiT
  (released sampler, strength selected on held-out seeds).
* **Guidance at equal NFE**: GG (`w = 0.1` on `t in [0.1, 0.7]`, fixed) alone, with GC and with AREX; mean
  guidance, PAG, CFG with an interval (weight and interval) and autoguidance (EDM2 preset, and its scale selected).
  The weights of the baselines are selected on held-out seeds, separately without and with GC, so that each
  configuration is tuned for itself; GG keeps the fixed setting, so the comparison is conservative for GG.
* **Ablations**: covariance model (isotropic, diagonal, DCT, low-rank k in {64, 256, 1024}, full), number of
  fitting images (500, 2000, 10000, 50000 with flips), Gaussian start, GG weight and interval, GC with stochastic
  DDIM, the end of the grid (a final step to 0, with and without its correction), rho = 7 instead of logSNR time
  steps, class-conditional vs unconditional Gaussian; GMMs.
* **Metrics**: FID (50k samples), FD_DINOv2, Inception score, precision and recall (k = 3), NFE, network forward
  passes and wall-clock time per sample (network vs solver overhead).
* **Not implemented**: SAG (self-attention guidance).

## Single runs

```bash
# DPM-Solver++(2M) + GC at 5 NFE on EDM CIFAR-10, 50k samples on 8 GPUs, then the metrics
torchrun --standalone --nproc_per_node=8 scripts/sample.py --model edm-cifar10-uncond-vp \
    --stats stats/cifar10.pt --solver dpmpp2m --gc --nfe 5 --seeds 0-49999 --out runs/test/2m_gc_5/s0
python scripts/evaluate.py --runs runs/test/2m_gc_5/s0 --ref refs/cifar10.pt
# + Gaussian guidance
... --gg 0.1 --gg-interval 0.1,0.7
# SiT-XL/2 with CFG 1.5 and GC centred at mu_c + w (mu_c - mu)
... --model sit-xl2-256 --stats stats/in256_latents.pt --cfg 1.5 --center cfg --solver unipc --gc --nfe 8
# tables
python scripts/collect_results.py runs/full/cifar10 --csv results/cifar10.csv
```

`python scripts/sample.py -h` lists every option. Model names are listed in `gcgg/models/__init__.py`.

## Conventions and implementation notes

* **Coordinates.** Every model is used through its denoiser in variance-exploding coordinates,
  `D(y, s) ~ E[x | x + s eps = y]`. Flow models use `x_t = t y`, `t = 1/(1+s)`; VP models use `x = sqrt(abar) y`.
* **Time steps** (`sampling.grid_spec`, `schedules.py`). On EDM / EDM2 models every solver runs as in the code
  behind its published EDM numbers: N intervals from 80 to 0.002 and the output is `y(0.002)`, with no extra
  denoising step (`end = smin`; the official DPM-Solver, UniPC and DPM-Solver-v3 samplers, and diff-sampler, with
  `denoise_to_zero=False`). DPM-Solver++ and UniPC use uniform logSNR steps, DEIS quadratic steps in VP time
  (diff-sampler's `time_uniform`, rho = 2), the other solvers EDM's rho = 7. AREX has no published EDM setting and
  also runs on rho = 7. `protocol/64_baseline_settings.sh` selects the time steps on held-out seeds, for AREX and for
  the multistep solvers alone and with GC-R, and `protocol/66_ddim_steps.sh` for DDIM, where the quadratic and linear
  steps of the DDIM paper (App. D.2, in VP time) join the candidates.
  Heun follows the Heun baseline of the DPM-Solver-v3 code: an even budget 2N is N Heun steps to 0.002, an odd
  budget 2N + 1 adds EDM's Euler step to 0. CAB keeps its official grid. Flow-matching models use uniform t from
  1e-3 to 1 (the step to t = 1 is part of the solver). lower_order_final as in those codes: first order at the last
  step, at most second order at the second-to-last. `--grid-end zero` restores the older convention (the last
  evaluation at 0.002, then a first-order step to 0), which wastes one evaluation (ablation).
* **Final step and GC.** GC corrects every step whose target noise level is positive, so on EDM grids every step;
  a step to `s = 0` (flow models, Heun at odd NFE) is not corrected, as in Algorithm 1, unless `--gc-final`
  (ablation). With the Wiener denoiser every solver with GC reproduces the exact Gaussian flow
  (`tests/test_gc_exact.py`, all solvers, covariance models and grid ends, to 1e-10).
* **Seeds.** Sample `i` uses seed `i` for its initial noise (and label `i mod K` for class-conditional models),
  so all methods share the noise. Parameter selection uses seeds from 1,000,000; AREX profiles from 23,000,000.
* **NFE.** One NFE is one call of the (guided) denoiser: CFG, autoguidance and PAG need two network passes per
  NFE (recorded as forward passes per sample). Heun uses `2N` NFE for `N` steps to 0.002 and `2N - 1` when its
  grid ends at 0. CAS uses two NFE per step (the denoiser and one Jacobian-vector product, as counted by its
  authors; the JVP is not a forward pass, so its forward count is lower).
* **Heun on flow-matching models** is the trapezoidal rule in flow time on the velocity (TorchCFM, SiT), not
  EDM's rule in s, which weights the second evaluation by t / t' and degenerates on the step from t = 0.001.
* **AREX** follows the official code (github.com/glasgow233/AREX @ 1024112: surrogate, residual profile on 50 Euler
  steps with 2048 samples, AB2/AB3
  quadrature, extrapolated profile, AREX-C calibration); `tests/test_equivalence.py` checks it against a copy of
  the official functions.
* **DPM-Solver-v3** runs the official sampler and statistics (`scripts/run_dpmv3.py`, or `--solver dpmv3` through
  `gcgg/dpmv3.py`, which gives the same samples and can start after a teleportation); **CAB** follows the
  official code (github.com/Anuska-Roy/CAB @ 941180a): for EDM `generate_cab.py` (Euler, AB2, then AB-p with the
  defect correction; `cab_edm` time steps), for flow-matching models `scheduling_cab.py` (the first two steps on the
  velocity in sigma = 1 - t, Euler then AB2 with weights 3/2, -1/2; then CAB on eps in lambda = s).
  `tests/test_official.py` runs both official functions against ours, and runs the DPM-Solver++, UniPC and Heun
  samplers of the DPM-Solver-v3 code (`codebases/edm/samplers`, which produced its published EDM numbers) against
  ours on the same grids, and the Euler, Heun, iPNDM and DEIS-tAB samplers of diff-sampler (github.com/zju-pi/
  diff-sampler @ 12513d1, the code of the AMED-Solver tables) against ours (`bash setup_third_party.sh` first; the
  tests are skipped without the repositories).
* **DEIS** is tAB (Zhang & Chen, 2023): Adams-Bashforth on eps with the exponential-integrator weights of a
  Lagrange basis in a time variable, the VP time of EDM on EDM models (diff-sampler's `deis_mode='tab'`, the variant
  with published EDM numbers; our weights use 64-point Gauss-Legendre instead of a 10^4-point Riemann sum), flow
  time on flow models, `--deis-time s` for rho-AB. The study uses three nodes (`--order 3`, tAB2: quadratic
  extrapolation, third order like DPM-Solver++(3M) and UniPC). The diff-sampler README reports four nodes (tAB3,
  `--order 4`), which `protocol/64_baseline_settings.sh` runs as well. **iPNDM** is the fixed-step Adams-Bashforth of
  order 4 on eps in s,
  with lower orders at the start, as in diff-sampler.
* **aDDIM** (Heek et al., 2024, Alg. 3) uses `x_var(s)` calibrated on training images
  (`scripts/calibrate_addim.py`, eta = 0.75). Alg. 3 applies the inflated update at every step, the last one
  included, which leaves a residual of norm `sqrt(d x_var(s_{N-1}))` in the output: negligible with the 64
  steps or more of its authors, not with 5-20. Whether the last step is plain DDIM (`--final-mean`) is selected on held-out
  seeds; the choice can only help the baseline.
* **CAS** (Schioppa et al., 2026) follows the reference code of their Appendix C: DDIM with the data prediction
  replaced by a sample of `N(D, s^2 dD/dy)`, one Hutchinson probe through a JVP, variances per ConvDCT (8 x 8)
  frequency averaged over channels, and the fixed variance 0.1 at the first step (their default; selected
  against the Tweedie estimate on held-out seeds); the weak guidance terms are held fixed in the JVP (their
  stop-gradient). Like aDDIM, the reference code also samples at the last step, so the output keeps the
  Gaussian posterior sample of the last level; `--final-mean` (posterior mean there) is selected jointly with the
  first-step variance on held-out seeds. With an exact Gaussian denoiser the loop samples the data exactly at any
  number of steps (checked); its authors report it as weak at very few steps.
  The JVP uses forward-mode AD (`torch.func.jvp`, with plain attention kernels); `--cas-jvp fd` uses a finite
  difference instead.
* **Teleportation** moves the initial noise with the exact Gaussian flow from the model's largest noise level to
  the selected level, then runs the solver on a fresh grid of the same family from that level, as
  `edm_analytical_massprod_O2.py` of github.com/Animadversio/GaussianTeleportationDiffusion (whose `edm_x_t_traj` is
  `GaussianModel.flow`), which runs EDM's Heun after the jump.  The authors' second experiment (Fig. 31) starts the
  samplers of the DPM-Solver-v3 code at the selected level instead: DPM-Solver++, UniPC and DPM-Solver-v3 of order 3 on
  uniform logSNR steps.  We pair it with DPM-Solver++(2M), and in `protocol/64_baseline_settings.sh` with UniPC, iPNDM
  and DPM-Solver-v3, whose statistics keep their noise levels.  Without teleportation, our FIDs of DPM-Solver++(3M),
  UniPC and DPM-Solver-v3 agree with that figure within 0.2 (`scripts/compare_published.py --table settings`).
* **Gaussian-optimised time steps** use the schedule family of Hurault et al. (`theory.generalized_sigma` of
  github.com/samuro95/diffusion-discretization-error, checked in `tests/test_conventions.py`, on their uniform time
  grid ending at 0). The authors fix `c = 0.006` and vary beta for Euler-Maruyama with 100 steps; we choose
  `(c, beta)` per NFE by the exact Frechet distance that the solver reaches on the Gaussian model of the data
  (`scripts/optimize_schedule.py`), which extends their criterion to few-step solvers.
* **Guidance baselines.** Autoguidance is EDM2's `ref_Dx.lerp(Dx, g)` with its FID preset (`g = 1.7`, tuned for 32
  Heun steps) and, as a second row, `g` selected on held-out seeds at each NFE. CFG with an interval uses the
  interval and weight selected jointly from the published intervals of Kynkaanniemi et al. (2024), Table 1
  (`cli.CFG_INTERVAL_PRESETS`, noise levels sigma in (lo, hi], with sigma = (1 - t) / t on flow models) and
  weights 1.5-4; the authors grid-searched both for each model. CFG on SiT acts on the first 3 latent channels, as
  SiT's `forward_with_cfg`. PAG replaces the attention matrix of the selected blocks by the identity.
* **Metrics.** Inception-v3 TorchScript features (StyleGAN2-ADA / EDM), FID with EDM's formula; DINOv2 ViT-L/14
  with EDM2's preprocessing (`GCGG_DINOV2_TF32=0` for strict float32 instead of TF32 matrix products, which are
  about 8x faster); precision / recall with k = 3 on Inception features against 50k reference images (the 10k
  ADM reference batch on ImageNet-256). References: EDM's CIFAR-10 statistics, EDM2's ImageNet-64 statistics, the ADM
  ImageNet-256 batch; the missing DINOv2 statistics are computed from the training images.
* **SANA** (`gcgg/models/sana.py`, `protocol/65_sana.sh`) follows the released pipeline (`SanaPipeline` of diffusers
  0.35.2, checkpoint `Efficient-Large-Model/Sana_600M_512px_diffusers` at a pinned revision) and the official AREX
  scripts for it: the time steps of the pipeline's scheduler (flow shift 3), CFG on all latent channels, the pipeline's
  instruction in front of every prompt, 300 tokens, bf16, noise drawn in blocks of 25 samples. The pipeline truncates
  its timesteps to integers, and DPM-Solver++ and UniPC do so here, alone and with GC; AREX evaluates between the grid
  points and passes 1000 sigma, as in its script (`--timesteps`). A prompt has no class mean, so `--center alpha` gives
  GC the center of AREX-C, `m1 + alpha (x1_hat - m1)` with the data prediction `x1_hat` of the solver's own first
  evaluation. The FID is that of the SANA toolkit (pytorch-fid weights, 512 x 512 images resized bilinearly), on
  samples that went through quality-95 JPEG as in the AREX script, against the MJHQ-30K images of the same prompts. The
  prompt file is sorted by category: its first 1,000 prompts, the held-out split of the AREX paper, are all from
  "animals". `tests/test_sana.py` runs diffusers' schedulers and pipeline, the official AREX scripts (self-samples,
  moments, alpha, profile, sampler) and the toolkit's FID against ours on a tiny random model, and
  `scripts/sana_check.py` repeats the comparison with the pipeline on the released weights.
* **Precision.** Gaussian statistics and feature statistics are accumulated in float64; TF32 is off during
  sampling. SiT runs in bf16 autocast (as AREX), SANA in bf16, the DDPM model in fp16, EDM / EDM2 in their native
  precision.
