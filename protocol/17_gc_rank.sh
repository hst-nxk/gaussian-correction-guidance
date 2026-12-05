#!/usr/bin/env bash
# GC restricted to the leading eigen-directions (--gc-rank), with the rank chosen on held-out seeds, and a test of
# why GC does not help OT-CFM.
#   (a) EDM (uvp, cvp): per solver and NFE, gc_rank selected by FID on the held-out seeds (scripts/select_rho.py, as
#       for the AREX rho), then FID on the evaluation seeds with that rank, and its trajectory error.  UniPC selects
#       its variant and the rank jointly.
#   (b) OT-CFM learns the flow of a minibatch-OT coupling, so its velocity is not the probability-flow ODE of the
#       independent coupling that the Gaussian flow of GC assumes; I-CFM (independent coupling) is the control.
#       Base, +GC and +GC with a selected rank on I-CFM: FID and trajectory error.
#   QUICK=1 bash protocol/17_gc_rank.sh          (about 3-4 h on one RTX 4090 with QUICK=1)
source "$(dirname "$0")/lib.sh"
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
RANKS=${RANKS:-"0.003,0.01,0.03,0.1,0.3,0"}   # 0 = all directions (the full GC)
SOLVERS=${SOLVERS:-"dpmpp2m ipndm deis unipc"}
TRAJ_SEEDS=${TRAJ_SEEDS:-2000000-2000499}
SEL="python scripts/select_rho.py --nfes $NFE_LIST --sel-seeds $SELSEEDS --ref $REF $ST"
need $REF stats/cifar10.pt

sel_args() {   # $1 solver, $2 profile prefix -> selection arguments (UniPC: variant and rank jointly)
    if [ "$1" = unipc ]; then echo "--param variant,gc_rank --values '1,2;$RANKS'"
    else echo "--param gc_rank --values $RANKS"; fi
}

jobs_begin gc_rank_sel
for M in uvp cvp icfm; do
    case $M in
        uvp)  MODEL="--model edm-cifar10-uncond-vp" ;;
        cvp)  MODEL="--model edm-cifar10-cond-vp" ;;
        icfm) MODEL="--model cfm-cifar10-icfm" ;;
    esac
    P=$PROF/cifar10_$M
    for s in $SOLVERS; do
        raw "[ -f ${P}_gcrank17_$s.json ] || $SEL $MODEL --solver $s --gc $(sel_args $s) --out ${P}_gcrank17_$s.json"
    done
done
jobs_run

jobs_begin gc_rank
for M in uvp cvp icfm; do
    case $M in
        uvp)  MODEL="--model edm-cifar10-uncond-vp" ;;
        cvp)  MODEL="--model edm-cifar10-cond-vp" ;;
        icfm) MODEL="--model cfm-cifar10-icfm" ;;
    esac
    P=$PROF/cifar10_$M
    R=$RUNS/gc_rank/$M
    TR=$RUNS/gc_rank_traj/cifar10_$M
    T="python scripts/traj_error.py $MODEL $ST --seeds $TRAJ_SEEDS --ref-cache $PROF/traj_ref_cifar10_$M.pt --skip-existing"
    for n in $NFES; do
        for s in $SOLVERS; do
            X=""; [ $s = unipc ] && [ $M = icfm ] && X="--variant bh2"
            job $REF $R/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc --select-from ${P}_gcrank17_$s.json
            raw "$T --solver $s --nfe $n --gc --select-from ${P}_gcrank17_$s.json --out $TR/${s}+gc-rsel_nfe$n.json"
            if [ $M = icfm ]; then     # the I-CFM rows that 10_cifar10.sh does not have
                job $REF $R/${s}_nfe$n $MODEL $ST --solver $s --nfe $n $X
                job $REF $R/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $X
                raw "$T --solver $s --nfe $n $X --out $TR/${s}_nfe$n.json"
                raw "$T --solver $s --nfe $n --gc $X --out $TR/${s}+gc_nfe$n.json"
            fi
        done
    done
done
jobs_run
collect gc_rank $RUNS/gc_rank
if [ "${DRY:-0}" != 1 ]; then
    python scripts/collect_traj.py $RUNS/gc_rank_traj --spectrum | tee results/gc_rank_traj_$TAG.md
    for f in $PROF/cifar10_*_gcrank17_*.json; do echo "$f: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" $f)"; done \
        | tee results/gc_rank_selected_$TAG.txt
fi
