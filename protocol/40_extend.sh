#!/usr/bin/env bash
# Tier 3 of the CIFAR-10 study (after protocol/10_cifar10.sh, with the same preparation):
#   (a) SEEDSETS_EXTRA (seed sets 1 and 2) for the rows of the main table at NFES_SEED (default 5 and 10), so that
#       these rows report the mean and standard deviation over three 50k seed sets (scripts/collect_results.py merges
#       the seed sets): EDM uncond-VP, the five higher-order solvers alone and with GC-R, AREX-AB2 / AB3 and
#       DPM-Solver-v3; I-CFM, the same solvers alone and with full GC (the selected rank is the full basis there,
#       except for UniPC), and AREX-AB2.
#   (b) NFES_HIGH (15 and 20 NFE), first seed set: the solvers with and without full GC, AREX-AB2 and CAB, to show
#       how the gains change with the number of steps (GC-R is not selected at these budgets).
# The selections of protocol/00_prepare_cifar10.sh already cover these budgets (SEL_NFES).
source "$(dirname "$0")/lib.sh"
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
NFES_SEED=${NFES_SEED:-"5 10"}
SOLV="dpmpp2m dpmpp3m unipc deis ipndm"
need $REF stats/cifar10.pt
jobs_begin cifar10_extend
HAVE_V3=0
[ -d third_party/DPM-Solver-v3/codebases/edm/statistics/edm-cifar10-32x32-uncond-vp ] && HAVE_V3=1

v3_job() {   # n k
    local d=$RUNS/cifar10/uvp/dpmv3_nfe$1/s$2
    raw "python scripts/run_dpmv3.py --nfe $1 --seeds $(seed_range $2) --batch $BATCH --metrics $METRICS" \
        "--timing --skip-existing --out $d && python scripts/evaluate.py --runs $d --ref $REF"
}

# (a) further seed sets for the main table
for M in uvp icfm; do
    case $M in
        uvp)  MODEL="--model edm-cifar10-uncond-vp"; RHO=rho; G=gc-rsel ;;
        icfm) MODEL="--model cfm-cifar10-icfm";      RHO=main_rho; G=gc ;;
    esac
    P=$PROF/cifar10_$M
    R=$RUNS/cifar10/$M
    need $P.pt ${P}_${RHO}_ab2.json ${P}_unipc.json
    for n in $NFES_SEED; do
        for s in $SOLV; do
            X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
            SEEDSETS=$SEEDSETS_EXTRA job $REF $R/${s}_nfe$n $MODEL $ST --solver $s --nfe $n $X
            if [ $G = gc-rsel ]; then
                SEEDSETS=$SEEDSETS_EXTRA job $REF $R/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc \
                    --select-from ${P}_gcrank_$s.json
            else
                SEEDSETS=$SEEDSETS_EXTRA job $REF $R/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $X
            fi
        done
        SCH="ab2"; [ $M = uvp ] && SCH="ab2 ab3"
        for sc in $SCH; do
            SEEDSETS=$SEEDSETS_EXTRA job $REF $R/arex-${sc}_nfe$n $MODEL $ST --solver arex --arex-scheme $sc --nfe $n \
                --profile $P.pt --arex-rho-from ${P}_${RHO}_$sc.json
        done
        if [ $M = uvp ] && [ $HAVE_V3 = 1 ]; then
            for k in $SEEDSETS_EXTRA; do v3_job $n $k; done
        fi
    done
done

# (b) higher budgets, first seed set
for M in uvp otcfm; do
    case $M in
        uvp)   MODEL="--model edm-cifar10-uncond-vp"; CAB="--grid cab_edm" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm";     CAB="" ;;
    esac
    P=$PROF/cifar10_$M
    R=$RUNS/cifar10/$M
    for n in $NFES_HIGH; do
        for s in $SOLV heun; do
            X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
            job $REF $R/${s}_nfe$n    $MODEL $ST --solver $s --nfe $n $X
            job $REF $R/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $X
        done
        job $REF $R/arex-ab2_nfe$n $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
            --arex-rho-from ${P}_rho_ab2.json
        job $REF $R/cab_nfe$n $MODEL $ST --solver cab --nfe $n $CAB
        if [ $M = uvp ] && [ $HAVE_V3 = 1 ]; then
            v3_job $n ${SEEDSETS%% *}
        fi
    done
done

jobs_run
collect cifar10 $RUNS/cifar10
