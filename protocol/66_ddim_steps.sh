#!/usr/bin/env bash
# Time steps of DDIM on the EDM models of CIFAR-10, and full GC with selected time steps (after 64_baseline_settings.sh,
# whose selections it reuses).  On the default steps of DDIM (EDM's rho = 7), GC raises its FID.
#   sel    FID of DDIM on the held-out seeds over five kinds of steps: the default, uniform logSNR and uniform flow-time
#          steps (the candidates of the other solvers in protocol 64) and the quadratic and linear steps of the DDIM
#          paper, each without GC and with GC on every R: 30 settings per NFE.  The best setting is selected for DDIM
#          alone, for GC-R (jointly with R) and for full GC; for the other solvers, the steps of full GC are selected
#          among the candidates of protocol 64.
#   runs   50k samples with every selected setting that has not run yet, at every NFE, and DDIM with its default steps
#          on the class-conditional model, alone and with full GC.
#   first  unconditional model, 5 and 10 NFE: GC only on the first steps of DDIM's default grid, those that end at
#          s >= 0.5 (three of five, six of ten) or at s >= 0.01 (all but the last).
#   traj   unconditional model, 5 and 10 NFE: distance to the converged ODE and variance per principal direction on
#          the flow-time and the quadratic steps, and with GC on the first steps only.
# results/ddim_steps_<TAG>.md: each solver alone, with full GC and with GC-R on its default and its selected steps.
# The unconditional model comes first (about 5 h on a free RTX 4090; DDIM at 5 and 10 NFE is ready after about 2 h),
# then the class-conditional one (5.5 h), then two more seed sets for DDIM with GC-R (40 min).  Finished work is
# skipped, so the same command continues an interrupted run.  DDIM_MODELS=uvp or cvp runs one model.  With DRY=1,
# before the selections exist, every possible job is listed.
#   DRY=1 bash protocol/66_ddim_steps.sh ;  bash protocol/66_ddim_steps.sh
source "$(dirname "$0")/lib.sh"
DDIM_MODELS=${DDIM_MODELS:-"uvp cvp"}
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
HELD=${RSELSEEDS:-1000000-1002499}                       # the held-out seeds of the other GC-R selections
need $REF stats/cifar10.pt

setup() {    # setup MODEL: unconditional (uvp) or class-conditional (cvp, without DPM-Solver++(3M) as in protocol 10)
    case $1 in
        uvp) MODEL="--model edm-cifar10-uncond-vp"; OTHERS="dpmpp2m dpmpp3m unipc deis ipndm" ;;
        cvp) MODEL="--model edm-cifar10-cond-vp"; OTHERS="dpmpp2m unipc deis ipndm" ;;
        *) echo "unknown model $1" >&2; exit 1 ;;
    esac
    P=$PROF/cifar10_$1
    R=$RUNS/cifar10/$1
    DDIM="$MODEL $ST --solver ddim --gc"
}

budgets() {  # budgets NFE...: those that are in NFES
    local n
    for n in "$@"; do case " $NFES " in *" $n "*) echo $n ;; esac; done
}

picked() {   # picked SELECTION NFE: its values, "grid_choice gc_rank" for DDIM; nothing if it has not run (DRY=1)
    if [ ! -f "$1" ]; then return 0; fi
    python -c "
import json, sys
best = json.load(open(sys.argv[1]))['best'][sys.argv[2]]
print(*('%g' % v for v in (best if isinstance(best, list) else [best])))" "$1" "$2"
}

new() {      # new SETTING OTHER...: the setting is none of the others, or is not known yet
    local x=$1 y
    shift
    if [ -z "$x" ]; then return 0; fi
    for y in "$@"; do if [ "$x" = "$y" ]; then return 1; fi; done
    return 0
}

ddim_runs() {    # ddim_runs NFE: DDIM alone, with GC-R and with full GC, each with the steps selected for it
    local alone joint full
    alone=$(picked ${P}_steps_ddim_alone.json $1)
    joint=$(picked ${P}_steps_ddim.json $1)
    full=$(picked ${P}_steps_ddim_full.json $1)
    # "0 -1" and "0 0" are the default steps without GC and with full GC: protocol/10_cifar10.sh (uvp), below (cvp)
    if new "$alone" "0 -1"; then
        job $REF $R/ddim-steps_nfe$1 $DDIM --nfe $1 --select-from ${P}_steps_ddim_alone.json
    fi
    if new "$joint" "0 -1" "0 0" "$alone"; then
        job $REF $R/ddim-steps+gc-rsel_nfe$1 $DDIM --nfe $1 --select-from ${P}_steps_ddim.json
    fi
    if new "$full" "0 0" "$joint"; then
        job $REF $R/ddim-steps+gc_nfe$1 $DDIM --nfe $1 --select-from ${P}_steps_ddim_full.json
    fi
}

full_runs() {    # full_runs NFE: full GC with the steps selected for it, for the other solvers
    local s full joint has
    for s in $OTHERS; do
        full=$(picked ${P}_steps_${s}_full.json $1)
        joint=$(picked ${P}_steps_$s.json $1)
        has="0 0"                                        # protocol/10_cifar10.sh ran full GC on the default steps, for
        if [ $s = unipc ]; then has="0 $(picked ${P}_unipc.json $1) 0"; fi      # UniPC with the variant selected alone
        if new "$full" "$has" "$joint"; then
            job $REF $R/$s-steps+gc_nfe$1 $MODEL $ST --solver $s --gc --nfe $1 --select-from ${P}_steps_${s}_full.json
        fi
    done
}

first_steps() {  # first_steps NFE: GC on the first steps of the default grid only; trajectories (unconditional model)
    local n=$1 g T TR=$RUNS/traj/cifar10_uvp
    job $REF $RUNS/gc_smin/uvp/ddim+gc-smin0.5_nfe$n $DDIM --nfe $n --gc-s-min 0.5
    job $REF $RUNS/gc_smin/uvp/ddim+gc-smin0.01_nfe$n $DDIM --nfe $n --gc-s-min 0.01
    need $PROF/traj_ref_cifar10_uvp.pt
    T="python scripts/traj_error.py $MODEL $ST --seeds ${TRAJ_SEEDS:-2000000-2001999} --skip-existing"
    T="$T --ref-cache $PROF/traj_ref_cifar10_uvp.pt --solver ddim --nfe $n"
    for g in 2 3; do
        raw "$T --grid-choice $g --out $TR/ddim-grid${g}_nfe$n.json"
        raw "$T --grid-choice $g --gc --out $TR/ddim-grid${g}+gc_nfe$n.json"
    done
    raw "$T --gc --gc-s-min 0.5 --out $TR/ddim+gc-smin0.5_nfe$n.json"
}

report() {
    if [ "${DRY:-0}" = 1 ]; then return 0; fi
    collect cifar10 $RUNS/cifar10 > /dev/null
    python scripts/steps_report.py results/cifar10_$TAG.csv --prof $PROF --nfes $NFE_LIST \
        --models $(echo $DDIM_MODELS | tr ' ' ',') | tee results/ddim_steps_$TAG.md
}

for m in $DDIM_MODELS; do
    setup $m
    need ${P}_gcrank_ddim.json ${P}_unipc.json
    for s in $OTHERS; do need ${P}_steps_$s.json; done

    # ---- selections: one job per kind of steps (the default steps are those of the existing selection of R)
    jobs_begin ddim_steps_sel_$m
    MERGE="--params grid_choice,gc_rank --add ${P}_gcrank_ddim.json grid_choice=0"
    for g in 1 2 3 4; do
        f=${P}_newsteps_ddim_grid$g.json
        raw "python scripts/select_rho.py --nfes $NFE_LIST --sel-seeds $HELD --ref $REF $DDIM --grid-choice $g" \
            "--param gc_rank --values=$GC_RANKS --extend --out $f"
        MERGE="$MERGE --add $f grid_choice=$g"
    done
    jobs_run || exit 1
    now python scripts/merge_sel.py ${P}_steps_ddim.json $MERGE
    now python scripts/merge_sel.py ${P}_steps_ddim_alone.json $MERGE --keep gc_rank=-1
    now python scripts/merge_sel.py ${P}_steps_ddim_full.json $MERGE --keep gc_rank=0
    for s in $OTHERS; do
        names=grid_choice,gc_rank
        if [ $s = unipc ]; then names=grid_choice,variant,gc_rank; fi
        now python scripts/merge_sel.py ${P}_steps_${s}_full.json --params $names --add ${P}_steps_$s.json \
            --keep gc_rank=0
    done

    # ---- 50k samples
    jobs_begin ddim_steps_$m
    for n in $(budgets 5 10); do ddim_runs $n; done
    if [ $m = uvp ]; then
        for n in $(budgets 5 10); do first_steps $n; done
    fi
    for n in $(budgets 4 6 8); do ddim_runs $n; done
    for n in $(budgets 5 10 4 6 8); do full_runs $n; done
    if [ $m = cvp ]; then                                # DDIM with its default steps: protocol 10 leaves it out here
        for n in $(budgets 5 10 4 6 8); do
            job $REF $R/ddim_nfe$n $MODEL $ST --solver ddim --nfe $n
            job $REF $R/ddim+gc_nfe$n $DDIM --nfe $n
        done
    fi
    jobs_run || exit 1
    report
done

# ---- two more seed sets for DDIM with GC-R at 5 and 10 NFE, as for the other solvers
case " $DDIM_MODELS " in
    *" uvp "*)
        setup uvp
        SEEDSETS=$SEEDSETS_EXTRA
        jobs_begin ddim_steps_seeds
        for n in $(budgets 5 10); do
            if new "$(picked ${P}_steps_ddim.json $n)" "0 -1" "$(picked ${P}_steps_ddim_alone.json $n)"; then
                job $REF $R/ddim-steps+gc-rsel_nfe$n $DDIM --nfe $n --select-from ${P}_steps_ddim.json
            fi
        done
        jobs_run || exit 1
        collect gc_smin $RUNS/gc_smin
        if [ "${DRY:-0}" != 1 ]; then
            python scripts/collect_traj.py $RUNS/traj --csv results/traj_cifar10_$TAG.csv > results/traj_cifar10_$TAG.md
        fi
        report ;;
esac
