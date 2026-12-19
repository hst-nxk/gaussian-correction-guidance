#!/usr/bin/env bash
# Per-step spectral diagnostic of the non-Gaussian remainder N = D_theta - D_G (scripts/remainder_spectrum.py): at
# every evaluation of the base solver (DPM-Solver++(2M), no GC, no guidance), the size of N relative to the Gaussian
# part and its change between consecutive evaluations, in 8 equal-count bins of principal directions.  Tests the
# premise of GC-R (Prop. gc (v), Prop. rank): the remainder varies slowly along the leading directions and fast along
# the low-variance ones, more so at few steps, and on ImageNet-64 more than on CIFAR-10.
#   CIFAR-10: EDM uncond-VP, I-CFM, OT-CFM at 5, 10 and 50 NFE;  ImageNet-64 (EDM2-S) at 5, 10 and 50 NFE.
#   REM_SEEDS (default 500 seeds, disjoint from FID and selection seeds).  About 15 min on one RTX 4090.
#   DRY=1 bash protocol/55_remainder.sh ;  bash protocol/55_remainder.sh
source "$(dirname "$0")/lib.sh"
REM_SEEDS=${REM_SEEDS:-2000000-2000499}
REM_NFES=${REM_NFES:-"5 10 50"}
need stats/cifar10.pt
O=$RUNS/remainder
for M in uvp icfm otcfm; do
    case $M in
        uvp)   MODEL="--model edm-cifar10-uncond-vp" ;;
        icfm)  MODEL="--model cfm-cifar10-icfm" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm" ;;
    esac
    for n in $REM_NFES; do
        now python scripts/remainder_spectrum.py $MODEL --stats stats/cifar10.pt --solver dpmpp2m --nfe $n \
            --seeds $REM_SEEDS --skip-existing --out $O/cifar10_$M/dpmpp2m_nfe$n.json
    done
done
if [ -f stats/img64.pt ]; then
    for n in $REM_NFES; do
        now python scripts/remainder_spectrum.py --model edm2-img64-s --stats stats/img64.pt --solver dpmpp2m \
            --nfe $n --seeds $REM_SEEDS --batch 100 --skip-existing --out $O/img64_s/dpmpp2m_nfe$n.json
    done
fi
echo "results in $O"
