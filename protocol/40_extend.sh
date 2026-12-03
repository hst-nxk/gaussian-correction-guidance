#!/usr/bin/env bash
# Tier 3 of the CIFAR-10 study (after protocol/10_cifar10.sh, with the same preparation):
#   (a) NFES_HIGH (15 and 20 NFE) for selected rows, to show how the gains change with the number of steps;
#   (b) SEEDSETS_EXTRA (seed sets 1 and 2) for the key rows at every main budget, so that these rows report the mean
#       and standard deviation over three 50k seed sets (scripts/collect_results.py merges the seed sets).
# The selections of protocol/00_prepare_cifar10.sh already cover these budgets (SEL_NFES).
source "$(dirname "$0")/lib.sh"
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
GG="--gg 0.1 --gg-interval 0.1,0.7"
need $REF stats/cifar10.pt
jobs_begin cifar10_extend
HAVE_V3=0
[ -d third_party/DPM-Solver-v3/codebases/edm/statistics/edm-cifar10-32x32-uncond-vp ] && HAVE_V3=1

# key rows of the main table: the two main solvers with and without GC, AREX, CAB, GG with GC
key_rows() {   # n
    local n=$1
    for s in dpmpp2m unipc; do
        X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
        job $REF $R/${s}_nfe$n    $MODEL $ST --solver $s --nfe $n $X
        job $REF $R/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $X
    done
    job $REF $R/arex-ab2_nfe$n $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
        --arex-rho-from ${P}_rho_ab2.json
    job $REF $R/cab_nfe$n $MODEL $ST --solver cab --nfe $n $CAB
    job $REF $R/dpmpp2m+gc+gg_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc $GG
}

v3_job() {   # n
    local d=$RUNS/cifar10/uvp/dpmv3_nfe$1/s$k
    raw "python scripts/run_dpmv3.py --nfe $1 --seeds $(seed_range $k) --batch $BATCH --metrics $METRICS" \
        "--timing --skip-existing --out $d && python scripts/evaluate.py --runs $d --ref $REF"
}

for M in uvp otcfm; do
    case $M in
        uvp)   MODEL="--model edm-cifar10-uncond-vp"; CAB="--grid cab_edm" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm";     CAB="" ;;
    esac
    P=$PROF/cifar10_$M
    R=$RUNS/cifar10/$M
    need $P.pt ${P}_rho_ab2.json ${P}_unipc.json
    # (a) higher budgets, first seed set: the key rows and the remaining solvers with and without GC
    for n in $NFES_HIGH; do
        key_rows $n
        for s in heun ipndm; do
            job $REF $R/${s}_nfe$n    $MODEL $ST --solver $s --nfe $n
            job $REF $R/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc
        done
        if [ $M = uvp ] && [ $HAVE_V3 = 1 ]; then
            k=${SEEDSETS%% *}; v3_job $n
        fi
    done
    # (b) further seed sets for the key rows at the main budgets
    for n in $NFES; do
        SEEDSETS=$SEEDSETS_EXTRA key_rows $n
        if [ $M = uvp ] && [ $HAVE_V3 = 1 ]; then
            for k in $SEEDSETS_EXTRA; do v3_job $n; done
        fi
    done
done

jobs_run
collect cifar10 $RUNS/cifar10
