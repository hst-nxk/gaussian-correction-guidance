#!/usr/bin/env bash
# Diagnosis (QUICK=1): does GC hurt FID through its late steps?  The spectral diagnosis of protocol/15 shows that,
# at 5 NFE on EDM, GC leaves the low-variance (high-frequency) directions with 1.4-2.5x the variance of the converged
# ODE for DPM-Solver++(2M), iPNDM, DEIS and DDIM, while UniPC and DPM-Solver++(3M) stay near 1 and gain in FID.
# Toy (scripts/gmm_gc_smin.py, exact denoisers): restricting GC in time (--gc-s-min) is harmful, while restricting it
# to the leading eigen-directions (--gc-rank) is clean: those directions are corrected, the others follow the base
# solver.  Here: GC on a fraction R of the leading directions (RANKS), FID (10k) and trajectory error; SMINS optional.
#   QUICK=1 bash protocol/16_gc_smin_sweep.sh        (about 1-2 h on one RTX 4090)
source "$(dirname "$0")/lib.sh"
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
SMINS=${SMINS:-""}
RANKS=${RANKS:-"0.003 0.01 0.03 0.1 0.3"}
SW_SOLVERS=${SW_SOLVERS:-"dpmpp2m ipndm deis unipc"}
SW_NFES=${SW_NFES:-"5 10"}
TRAJ_SEEDS=${TRAJ_SEEDS:-2000000-2000499}
need $REF stats/cifar10.pt
jobs_begin gc_smin
for M in uvp otcfm; do
    case $M in
        uvp)   MODEL="--model edm-cifar10-uncond-vp" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm" ;;
    esac
    P=$PROF/cifar10_$M
    R_DIR=$RUNS/gc_smin/$M
    T="python scripts/traj_error.py $MODEL $ST --seeds $TRAJ_SEEDS --ref-cache $PROF/traj_ref_cifar10_$M.pt --skip-existing"
    for n in $SW_NFES; do
        for s in $SW_SOLVERS; do
            X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
            for R in $RANKS; do
                job $REF $R_DIR/${s}+gc-r${R}_nfe$n $MODEL $ST --solver $s --nfe $n --gc --gc-rank $R $X
                raw "$T --solver $s --nfe $n --gc --gc-rank $R $X --out $RUNS/gc_smin_traj/cifar10_$M/${s}+gc-r${R}_nfe$n.json"
            done
            for S in $SMINS; do
                job $REF $R_DIR/${s}+gc-smin${S}_nfe$n $MODEL $ST --solver $s --nfe $n --gc --gc-s-min $S $X
                raw "$T --solver $s --nfe $n --gc --gc-s-min $S $X --out $RUNS/gc_smin_traj/cifar10_$M/${s}+gc-smin${S}_nfe$n.json"
            done
        done
    done
done
jobs_run
collect gc_smin $RUNS/gc_smin
if [ "${DRY:-0}" != 1 ]; then
    python scripts/collect_traj.py $RUNS/gc_smin_traj --spectrum | tee results/gc_smin_traj_$TAG.md
fi
