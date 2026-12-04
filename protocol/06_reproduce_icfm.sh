#!/usr/bin/env bash
# Reproduction of the published CIFAR-10 numbers of AREX and of the flow-model baselines, before the main study.
#   Lin et al. (2026, AREX), Table 1: TorchCFM I-CFM checkpoint (cfm_cifar10_weights_step_400000.pt), uniform t grid
#   on [1e-3, 1], 50k samples, pytorch-fid against the training set, rho selected per NFE on 10k held-out samples:
#     AREX-AB2 12.20 / 5.39 / 3.50, AREX-AB3 12.35 / 5.58 / 3.60, CAB 23.77 / 8.91 / 5.85,
#     Euler 51.88 / 17.46 / 9.15, DPM-Solver++ 43.18 / 11.48 / 6.74, UniPC 36.53 / 10.49 / 7.14   at NFE 4 / 8 / 16;
#     AREX-AB2 without the residual profile 23.67 at NFE 4 (revised paper, Table 14, quoted in the ICLR rebuttal)
#   (their DPM-Solver++ and UniPC are the diffusers schedulers with the order selected on held-out seeds; ours report
#   the better of orders 2 and 3, UniPC bh2 as in diffusers).  Our FID uses EDM's Inception statistics of the same
#   training set; the two implementations differ by a few hundredths at this sample size.
# Output: results/reproduce_icfm_<TAG>.md and the comparison of scripts/compare_published.py --table arex.
#   bash protocol/06_reproduce_icfm.sh          (about 3 h on one RTX 4090)
source "$(dirname "$0")/lib.sh"
SEEDSETS="0"
NSAMP=50000
METRICS=${REPRO_METRICS:-inception}
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
MODEL="--model cfm-cifar10-icfm"
P=$PROF/cifar10_icfm
R=$RUNS/reproduce/cifar10_icfm
RN="4,8,16"
need $REF stats/cifar10.pt ckpt/cfm_cifar10_weights_step_400000.pt
SEL="python scripts/select_rho.py --nfes $RN --sel-seeds $SELSEEDS --ref $REF $ST"

# 1) AREX residual profile and rho (AB2, AB3) of the I-CFM field
jobs_begin reproduce_icfm_prep
raw "( [ -f $P.pt ] || python scripts/measure_profile.py $MODEL $ST --out $P.pt )" \
    "&& ( [ -f ${P}_rho_ab2.json ] || $SEL $MODEL --solver arex --arex-scheme ab2 --profile $P.pt --out ${P}_rho_ab2.json )" \
    "&& ( [ -f ${P}_rho_ab3.json ] || $SEL $MODEL --solver arex --arex-scheme ab3 --profile $P.pt --out ${P}_rho_ab3.json )" \
    "&& ( [ -f ${P}_rho_ab2_nophi.json ] || $SEL $MODEL --solver arex --arex-scheme ab2 --profile $P.pt --arex-no-phi" \
    "--out ${P}_rho_ab2_nophi.json )"
jobs_run

# 2) 50k samples per method and NFE
jobs_begin reproduce_icfm
for n in 4 8 16; do
    job $REF $R/ddim_nfe$n          $MODEL --solver ddim --nfe $n
    job $REF $R/dpmpp2m_nfe$n       $MODEL --solver dpmpp2m --nfe $n
    job $REF $R/dpmpp3m_nfe$n       $MODEL --solver dpmpp3m --nfe $n
    job $REF $R/unipc-bh2-o2_nfe$n  $MODEL --solver unipc --order 2 --variant bh2 --nfe $n
    job $REF $R/unipc-bh2-o3_nfe$n  $MODEL --solver unipc --order 3 --variant bh2 --nfe $n
    job $REF $R/cab_nfe$n           $MODEL --solver cab --nfe $n
    job $REF $R/arex-ab2_nfe$n      $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
        --arex-rho-from ${P}_rho_ab2.json
    job $REF $R/arex-ab3_nfe$n      $MODEL $ST --solver arex --arex-scheme ab3 --nfe $n --profile $P.pt \
        --arex-rho-from ${P}_rho_ab3.json
    # without the residual profile (AREX rebuttal, Table 14: 23.67 at 4 NFE)
    job $REF $R/arex-ab2-nophi_nfe$n $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
        --arex-no-phi --arex-rho-from ${P}_rho_ab2_nophi.json
done
jobs_run
collect reproduce_icfm $R
if [ "${DRY:-0}" != 1 ]; then
    python scripts/compare_published.py results/reproduce_icfm_$TAG.csv --table arex \
        | tee results/reproduce_icfm_vs_published_$TAG.md
fi
