#!/usr/bin/env bash
# Controls asked for by a pre-submission review (CIFAR-10 only, a few hours on one RTX 4090):
# (1) FID of the converged learned ODE (DPM-Solver++(3M) at 100 NFE) for every CIFAR-10 model, to separate the
#     error of the network from that of the solver.
# (2) Stability of the GC-R selection: the rank selection is repeated on a second, disjoint draw of 2.5k held-out
#     seeds (RSELSEEDS2) for the unconditional EDM model and I-CFM; results/gc_rank_draw2_<TAG>.txt lists both.
# (3) UniPC with a fixed variant (bh1 and bh2), base and GC-R with the rank selected within that variant
#     (scripts/restrict_sel.py, no new evaluations), 50k samples at 5 and 10 NFE on the same two models.
#   DRY=1 bash protocol/46_review.sh ;  bash protocol/46_review.sh
source "$(dirname "$0")/lib.sh"
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
RSELSEEDS2=${RSELSEEDS2:-1002500-1004999}
RV_NFES=${RV_NFES:-"5 10"}
GC_SOLVERS="dpmpp2m dpmpp3m unipc deis ipndm"
need $REF stats/cifar10.pt
model_of() {
    case $1 in
        uvp)   echo "--model edm-cifar10-uncond-vp" ;;
        cvp)   echo "--model edm-cifar10-cond-vp" ;;
        icfm)  echo "--model cfm-cifar10-icfm" ;;
        otcfm) echo "--model cfm-cifar10-otcfm" ;;
    esac
}
for M in uvp icfm; do
    for v in 1 2; do
        need $PROF/cifar10_${M}_gcrank_unipc.json
        now python scripts/restrict_sel.py $PROF/cifar10_${M}_gcrank_unipc.json \
            $PROF/cifar10_${M}_gcrank_unipc_bh$v.json --fix variant=$v
    done
done

jobs_begin review
# (2) second selection draw
RSEL="python scripts/select_rho.py --nfes $NFE_LIST --sel-seeds $RSELSEEDS2 --ref $REF $ST"
for M in uvp icfm; do
    gc_rank_jobs "$(model_of $M)" $PROF/cifar10_${M}_draw2 "$GC_SOLVERS"
done
# (1) converged ODE
for M in uvp cvp icfm otcfm; do
    job $REF $RUNS/cifar10_ref/$M/dpmpp3m_nfe100 $(model_of $M) $ST --solver dpmpp3m --nfe 100
done
# (3) UniPC with a fixed variant
for M in uvp icfm; do
    R=$RUNS/cifar10_unipcfix/$M
    for n in $RV_NFES; do
        for v in 1 2; do
            job $REF $R/unipc-bh${v}_nfe$n         $(model_of $M) $ST --solver unipc --variant bh$v --nfe $n
            job $REF $R/unipc-bh${v}+gc-rsel_nfe$n $(model_of $M) $ST --solver unipc --nfe $n --gc \
                --select-from $PROF/cifar10_${M}_gcrank_unipc_bh$v.json
        done
    done
done
jobs_run || exit 1
if [ "${DRY:-0}" != 1 ]; then
    for M in uvp icfm; do
        for s in $GC_SOLVERS; do
            a=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" $PROF/cifar10_${M}_gcrank_$s.json)
            b=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" $PROF/cifar10_${M}_draw2_gcrank_$s.json)
            echo "$M $s draw1 $a"
            echo "$M $s draw2 $b"
        done
    done | tee results/gc_rank_draw2_$TAG.txt
fi
collect cifar10_review $RUNS/cifar10_ref
collect cifar10_unipcfix $RUNS/cifar10_unipcfix
