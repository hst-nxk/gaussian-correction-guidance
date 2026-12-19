#!/usr/bin/env bash
# Ablations of the design of GC and GG (after 50_ablations.sh; CIFAR-10, 10k samples, one seed set, as there).
# (A) Directions of GC-R: the R leading principal directions (the method) against the R trailing ones and three draws
#     of R random directions, at the R selected on held-out seeds: DPM-Solver++(2M) at 5 and 10 NFE, iPNDM and DEIS
#     at 5 NFE (EDM uncond-VP).  Also the integration error and the variance per band of directions
#     (traj_error.py, 2000 seeds) for DPM-Solver++(2M) at 5 NFE.
# (B) History of the Gaussian solver: the surrogate history (the method) against the actual earlier states, with GC-R
#     at the selected R for DPM-Solver++(2M), (3M), DEIS and iPNDM at 5 and 10 NFE, and the integration error of
#     full GC at 5, 10 and 20 NFE (the surrogate rows exist from 15_traj_cifar10.sh).  scripts/gc_history_order.py
#     and gc_history_scalar.py give the convergence orders on exact
#     mixtures and on a scalar problem with a closed-form solution (CPU; run here as well).
# (C) The Gaussian reference of GG alone (no GC): w = 0.1 on t in [0.1, 0.7] with the mean only (mean guidance),
#     an isotropic, diagonal, DCT or full covariance, on EDM uncond-VP and cond-VP at 5 and 10 NFE.
#   DRY=1 bash protocol/56_gc_ablations.sh ;  bash protocol/56_gc_ablations.sh     (about 2 h on one RTX 4090)
source "$(dirname "$0")/lib.sh"
NSAMP=${ABL_NSAMP:-10000}
SEEDSETS=${ABL_SEEDSETS:-"0"}
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
P=$PROF/cifar10_uvp
need $REF stats/cifar10.pt $PROF/traj_ref_cifar10_uvp.pt
for s in dpmpp2m dpmpp3m deis ipndm; do need ${P}_gcrank_$s.json; done
jobs_begin gc_ablations

MODEL="--model edm-cifar10-uncond-vp"
R=$RUNS/ablations/cifar10_uvp
TR="python scripts/traj_error.py $MODEL $ST --seeds 2000000-2001999 --ref-cache $PROF/traj_ref_cifar10_uvp.pt --skip-existing"
TO=$RUNS/traj_abl/cifar10_uvp

# (A) directions
for cfg in "dpmpp2m 5" "dpmpp2m 10" "ipndm 5" "deis 5"; do
    set -- $cfg; s=$1; n=$2
    SEL="--select-from ${P}_gcrank_$s.json"
    job $REF $R/base/${s}_nfe$n         $MODEL $ST --solver $s --nfe $n
    job $REF $R/dirs-top/${s}+gc_nfe$n  $MODEL $ST --solver $s --nfe $n --gc $SEL
    job $REF $R/dirs-bottom/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $SEL --gc-dirs bottom
    for seed in 0 1 2; do
        job $REF $R/dirs-random$seed/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $SEL --gc-dirs random \
            --gc-dirs-seed $seed
    done
done
SEL="--select-from ${P}_gcrank_dpmpp2m.json"
raw "$TR --solver dpmpp2m --nfe 5 --gc $SEL --out $TO/dpmpp2m+gc-rsel_nfe5.json"
raw "$TR --solver dpmpp2m --nfe 5 --gc $SEL --gc-dirs bottom --out $TO/dpmpp2m+gc-rsel-bottom_nfe5.json"
raw "$TR --solver dpmpp2m --nfe 5 --gc $SEL --gc-dirs random --gc-dirs-seed 0 --out $TO/dpmpp2m+gc-rsel-random0_nfe5.json"

# (B) history
for s in dpmpp2m dpmpp3m deis ipndm; do
    SEL="--select-from ${P}_gcrank_$s.json"
    for n in 5 10; do
        job $REF $R/hist-surrogate/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc $SEL
        job $REF $R/hist-actual/${s}+gc-rsel_nfe$n    $MODEL $ST --solver $s --nfe $n --gc $SEL --gc-history actual
    done
    for n in 5 10 20; do
        raw "$TR --solver $s --nfe $n --gc --gc-history actual --out $TO/${s}+gc-hist-actual_nfe$n.json"
    done
done
raw "python scripts/gc_history_order.py --out results/gc_history_order.json"
raw "python scripts/gc_history_scalar.py --out results/gc_history_scalar.json"

# (C) the Gaussian reference of GG, without GC
for M in uvp cvp; do
    case $M in
        uvp) MODEL="--model edm-cifar10-uncond-vp" ;;
        cvp) MODEL="--model edm-cifar10-cond-vp" ;;
    esac
    RG=$RUNS/ablations/cifar10_$M/gg-ref
    for n in 5 10; do
        job $REF $RG/none/dpmpp2m_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n
        job $REF $RG/mean/dpmpp2m+mg_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --mg 0.1 --mg-interval 0.1,0.7
        for g in iso diag dct full; do
            job $REF $RG/$g/dpmpp2m+gg_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gauss $g --gg 0.1 --gg-interval 0.1,0.7
        done
    done
done

jobs_run
collect gc_ablations $RUNS/ablations
[ "${DRY:-0}" = 1 ] || python scripts/collect_traj.py $TO --spectrum --csv results/traj_abl_$TAG.csv | tee results/traj_abl_$TAG.md
