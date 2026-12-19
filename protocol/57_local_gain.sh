#!/usr/bin/env bash
# Per-direction gain of GC in the local error (scripts/local_gain.py): along a fine reference solve of the network's
# ODE, at every step of DPM-Solver++(2M) the local error e of the base solver and its local error d on the Gaussian
# part (the correction GC adds), from the same state and history.  Reports G_b = E|e_b|^2 - E|e_b - d_b|^2, the sum
# of d_i (2 e_i - d_i) over each of 8 equal-count bins of principal directions, and the cumulative gain of correcting
# the R leading directions.  Tests directly the mechanism behind GC-R (App. F): G_b > 0 in the leading bins and
# G_b <= 0 where the network departs from its Gaussian part.
#   CIFAR-10: EDM uncond-VP, I-CFM, OT-CFM;  ImageNet-64 (EDM2-S);  5 and 10 NFE.
#   LG_SEEDS (default 500 seeds, disjoint from FID and selection seeds).  The reference uses 128 substeps per step
#   and a 64-substep check of its own error.  About 2 h on one RTX 4090 (ImageNet-64 about 1 h).
#   DRY=1 bash protocol/57_local_gain.sh ;  bash protocol/57_local_gain.sh
source "$(dirname "$0")/lib.sh"
LG_SEEDS=${LG_SEEDS:-2000000-2000499}
LG_NFES=${LG_NFES:-"5 10"}
need stats/cifar10.pt
O=$RUNS/local_gain
for M in uvp icfm otcfm; do
    case $M in
        uvp)   MODEL="--model edm-cifar10-uncond-vp" ;;
        icfm)  MODEL="--model cfm-cifar10-icfm" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm" ;;
    esac
    for n in $LG_NFES; do
        now python scripts/local_gain.py $MODEL --stats stats/cifar10.pt --solver dpmpp2m --nfe $n \
            --seeds $LG_SEEDS --skip-existing --out $O/cifar10_$M/dpmpp2m_nfe$n.json
    done
done
if [ -f stats/img64.pt ]; then
    for n in $LG_NFES; do
        now python scripts/local_gain.py --model edm2-img64-s --stats stats/img64.pt --solver dpmpp2m \
            --nfe $n --seeds $LG_SEEDS --batch 100 --skip-existing --out $O/img64_s/dpmpp2m_nfe$n.json
    done
fi
echo "results in $O"
