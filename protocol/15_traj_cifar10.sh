#!/usr/bin/env bash
# Integration error on CIFAR-10 (tier 1, after protocol/00_prepare_cifar10.sh): end point of each sampler against
# DPM-Solver++(3M) at 500 NFE on the same probability-flow ODE, from the same noise (scripts/traj_error.py).
# FID mixes integration error with network bias (a few-step sampler can beat the converged ODE in FID); this table
# measures whether GC reduces the error of the solver itself, at every budget including 15 and 20 NFE, where AREX
# no longer helps (AREX rebuttal) while the GC correction shrinks with the step (Proposition 3 (v)).
#   EDM uncond-VP and TorchCFM OT-CFM; DDIM, DPM-Solver++(2M), (3M), UniPC, DEIS, iPNDM with and without GC; AREX-AB2
#   with and without its residual profile.  Heun (odd budgets end at s = 0) and CAB (grid to 0) are left out so that
#   all end points sit at the reference's last noise level.
# TRAJ_SEEDS (default 2000 seeds, disjoint from FID and selection seeds); TRAJ_NFES (default NFES and NFES_HIGH).
# Cost: about 1.5 h per model on one RTX 4090 (reference about a third of it).
source "$(dirname "$0")/lib.sh"
if [ "${QUICK:-0}" = 1 ]; then
    TRAJ_SEEDS=${TRAJ_SEEDS:-2000000-2000499}
    TRAJ_NFES=${TRAJ_NFES:-$NFES}
fi
TRAJ_SEEDS=${TRAJ_SEEDS:-2000000-2001999}
TRAJ_NFES=${TRAJ_NFES:-"$NFES $NFES_HIGH"}
ST="--stats stats/cifar10.pt"
need stats/cifar10.pt
jobs_begin traj_cifar10

TRAJ_MODELS=${TRAJ_MODELS:-"uvp otcfm icfm"}
for M in $TRAJ_MODELS; do
    case $M in
        uvp)   MODEL="--model edm-cifar10-uncond-vp" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm" ;;
        icfm)  MODEL="--model cfm-cifar10-icfm" ;;
    esac
    P=$PROF/cifar10_$M
    RA=rho_ab2; RN=rho_ab2_nophi
    [ $M = icfm ] && RA=main_rho_ab2 && RN=""
    O=$RUNS/traj/cifar10_$M
    need ${P}_unipc.json $P.pt ${P}_$RA.json ${RN:+${P}_$RN.json}
    T="python scripts/traj_error.py $MODEL $ST --seeds $TRAJ_SEEDS --ref-cache $PROF/traj_ref_cifar10_$M.pt --skip-existing"
    # one chained job per model: the first command writes the reference that the others read
    cmds=()
    for n in $TRAJ_NFES; do
        for s in ddim dpmpp2m dpmpp3m unipc deis ipndm; do
            X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
            cmds+=("$T --solver $s --nfe $n $X --out $O/${s}_nfe$n.json")
            cmds+=("$T --solver $s --nfe $n --gc $X --out $O/${s}+gc_nfe$n.json")
            if echo " $NFES " | grep -q " $n "; then
                cmds+=("$T --solver $s --nfe $n --gc --select-from ${P}_gcrank_$s.json --out $O/${s}+gc-rsel_nfe$n.json")
            fi
        done
        A="$T --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt"
        RNF=$SEL_NFES; [ $M = icfm ] && RNF=$NFES      # NFEs at which the AREX rho was selected
        if echo " $RNF " | grep -q " $n "; then
            cmds+=("$A --arex-rho-from ${P}_$RA.json --out $O/arex-ab2_nfe$n.json")
        fi
        if [ -n "$RN" ] && echo " $NFES " | grep -q " $n "; then
            cmds+=("$A --arex-no-phi --arex-rho-from ${P}_rho_ab2_nophi.json --out $O/arex-ab2-nophi_nfe$n.json")
        fi
    done
    line=""
    for c in "${cmds[@]}"; do
        line="${line:+$line && }$c"
    done
    raw "$line"
done
jobs_run
if [ "${DRY:-0}" != 1 ]; then
    python scripts/collect_traj.py $RUNS/traj --csv results/traj_cifar10_$TAG.csv | tee results/traj_cifar10_$TAG.md
fi
