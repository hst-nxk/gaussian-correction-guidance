#!/usr/bin/env bash
# Reproduction of published numbers of the baselines on EDM CIFAR-10 (uncond-VP), with 50k samples as in the papers,
# before the main study: our ports against the FIDs their authors report for the same model and setting.
#   DPM-Solver-v3 (Zheng et al., 2023), Table 1, EDM block (50k, logSNR 80 -> 0.002, order 3, no denoising step):
#     DPM-Solver++ 24.54 / 11.85 / 4.36 / 2.91, UniPC (better of bh1, bh2) 23.52 / 11.10 / 3.86 / 2.85,
#     Heun 320.80 / 103.86 / 39.66 / 16.57, DPM-Solver-v3 12.21 / 8.56 / 3.50 / 2.51   at NFE 5 / 6 / 8 / 10
#   diff-sampler (Zhou et al., code of AMED-Solver; README, "FID on CIFAR-10"; even NFE = AMED Table 10), rho = 7
#   grid to 0.002, DEIS-tAB3 (cubic extrapolation, four nodes: --order 4) on quadratic VP time:
#     DDIM 49.66 / 35.62 / 22.32 / 15.69, iPNDM-4 13.59 / 7.05 / 3.69 / 2.77, DEIS-tAB3 14.39 / 9.40 / 5.55 / 4.09
#     at NFE 5 / 6 / 8 / 10; Heun 99.74 / 38.06 / 15.93 at NFE 6 / 8 / 10
# Differences of a few tenths are expected (other seeds; our FID uses EDM's reference statistics).  Output:
# results/reproduce_cifar10.md and the comparison of scripts/compare_published.py.
#   bash protocol/05_reproduce_cifar10.sh          (about 4.5 h on one RTX 4090)
source "$(dirname "$0")/lib.sh"
SEEDSETS="0"
NSAMP=50000
METRICS=${REPRO_METRICS:-inception}
REF=refs/cifar10.pt
MODEL="--model edm-cifar10-uncond-vp"
R=$RUNS/reproduce/cifar10_uvp
need $REF
jobs_begin reproduce_cifar10
for n in 5 6 8 10; do
    job $REF $R/dpmpp3m_nfe$n     $MODEL --solver dpmpp3m --nfe $n
    job $REF $R/unipc-bh1_nfe$n   $MODEL --solver unipc --order 3 --variant bh1 --nfe $n
    job $REF $R/unipc-bh2_nfe$n   $MODEL --solver unipc --order 3 --variant bh2 --nfe $n
    job $REF $R/heun_nfe$n        $MODEL --solver heun --nfe $n
done
for n in 5 6 8 10; do
    job $REF $R/ddim_nfe$n        $MODEL --solver ddim --nfe $n
    job $REF $R/ipndm_nfe$n       $MODEL --solver ipndm --order 4 --nfe $n
    job $REF $R/deis-tab3_nfe$n   $MODEL --solver deis --order 4 --nfe $n
done
if [ -d third_party/DPM-Solver-v3/codebases/edm/statistics/edm-cifar10-32x32-uncond-vp ]; then
    for n in 5 6 8 10; do
        d=$R/dpmv3_nfe$n/s0
        raw "python scripts/run_dpmv3.py --nfe $n --seeds $(seed_range 0) --batch $BATCH --metrics $METRICS" \
            "--timing --skip-existing --out $d && python scripts/evaluate.py --runs $d --ref $REF"
    done
fi
jobs_run
collect reproduce_cifar10 $R
if [ "${DRY:-0}" != 1 ]; then
    python scripts/compare_published.py results/reproduce_cifar10_$TAG.csv | tee results/reproduce_cifar10_vs_published_$TAG.md
fi
