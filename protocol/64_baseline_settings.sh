#!/usr/bin/env bash
# Settings that the scripts above keep at one value, examined like the other parameters: FID on the held-out seeds, then
# 50k runs where the choice changes.
#   arex  time steps of AREX on the EDM and EDM2 models.  Its authors use steps uniform in flow time on flow models and
#         report no EDM results; the scripts above run it on EDM's rho = 7 steps.  Here uniform logSNR steps and
#         uniform flow-time steps join the candidates, jointly with the node position rho, as for aDDIM and CAS.
#   tele  analytical teleportation with the solvers of its authors' second experiment, UniPC and DPM-Solver-v3 (the
#         scripts above combine it with DPM-Solver++(2M) only): the noise level, for UniPC jointly with the variant.
#         On the EDM models of CIFAR-10 also with iPNDM, and with GC-R after the jump (level, variant and R jointly).
#   cab   order 2 or 3 of CAB on every model where it runs (the scripts above use order 2; gamma = 0.9 in both), and both
#         orders on the class-conditional EDM model of CIFAR-10, where it had not run.  Its paper reports FIDs for
#         "CIFAR-10 (VP)" (scripts/compare_published.py) and calls the model unconditional, but its FID of 1.77 at 40
#         NFE is below the 1.97 of EDM's unconditional model.
#   deis  DEIS with four nodes on the unconditional EDM model of CIFAR-10: alone, with GC and with GC-R.  The solver
#         option --order counts nodes.  The scripts above use three (tAB2 of Zhang & Chen, third order like
#         DPM-Solver++(3M) and UniPC); the diff-sampler README reports four (tAB3).
#   unipc order 2 or 3 of UniPC on SiT with CFG 1.5 (the scripts above use order 3, the diffusers documentation advises
#         order 2 for guided sampling), alone and with GC-R (jointly with its variant and R).
#   steps the same choice of time steps as for AREX for the multistep solvers on these models, alone and with GC-R
#         (jointly with R): the default steps of each solver, uniform logSNR and uniform flow-time steps.
#   traj  integration errors on the CIFAR-10 models, against the references of protocol/15_traj_cifar10.sh: AREX-AB3,
#         and AREX and GC-R with the time steps that the parts arex and steps selected.
# The parts run one after the other in this order, each with its selections first and then its runs, so that every
# finished part is complete by itself.  The selections and the comparison with published values are printed to
# results/baseline_settings_<TAG>.txt.  A choice that stays as it was needs no new run; the others run under a new name
# (arex-ab2-steps, unipc-steps, unipc-steps+gc-rsel, cab3, ...), with the seed sets of the row they stand beside.
# Finished work is skipped, so the script can be stopped and started again with the same command.
#   SETTINGS_PARTS (default "arex tele cab deis unipc steps traj") restricts or reorders the parts, SETTINGS_MODELS
#   (default "uvp cvp img64 icfm otcfm sit") the models.
#   One free RTX 4090: 46 h if no choice changes, up to 95 h if every choice does (arex 8 to 17 h, tele 26 h, cab 3 to
#   7 h, deis 3 h, unipc 2 to 13 h, steps 5 to 29 h, traj under 1 h).
#   DRY=1 bash protocol/64_baseline_settings.sh ;  bash protocol/64_baseline_settings.sh
# With DRY=1 the second job file of a part lists every run that could be needed.
source "$(dirname "$0")/lib.sh"
SETTINGS_PARTS=${SETTINGS_PARTS:-"arex tele cab deis unipc steps traj"}
set -- $SETTINGS_PARTS
if [ $# -gt 1 ]; then
    trap 'exit 130' INT TERM
    failed=""
    for part in "$@"; do
        echo "---- $part"
        SETTINGS_PARTS=$part bash "$ROOT/protocol/64_baseline_settings.sh" || failed="$failed $part"
    done
    if [ -n "$failed" ]; then echo "parts with failed jobs:$failed (the same command runs them again)" >&2; exit 1; fi
    exit 0
fi
AREX_ROWS="uvp:ab3 cvp:ab3 img64:ab2 uvp:ab2 cvp:ab2 img64:ab3 cvp:gg uvp:gg img64:gg"    # gg: AB2 with GG
STEP_ROWS="uvp:unipc uvp:deis uvp:ipndm uvp:dpmpp3m uvp:dpmpp2m img64:unipc img64:ipndm img64:dpmpp3m img64:deis"
STEP_ROWS="$STEP_ROWS img64:dpmpp2m cvp:unipc cvp:deis cvp:ipndm cvp:dpmpp2m"
CAB_MODELS="uvp cvp icfm otcfm img64 sit"
TELE_ROWS="uvp:unipc uvp:dpmv3 cvp:unipc uvp:ipndm cvp:ipndm icfm:unipc otcfm:unipc img64:unipc sit:unipc"
TELE_GC_ROWS="uvp:unipc cvp:unipc uvp:ipndm cvp:ipndm"   # with GC-R after the jump
TELE_LEVELS=2,5,10,20,40                                 # the levels of the DPM-Solver++(2M) selections
UNIPC_ROWS="cfg1.5:5,10 cfg1.5_nfe48:8"                  # selections of GC-R with order 3; at 4 NFE both orders agree
SETTINGS_MODELS=${SETTINGS_MODELS:-"uvp cvp img64 icfm otcfm sit"}
pick() {   # the rows (MODEL or MODEL:ROW) whose model is in SETTINGS_MODELS
    local r
    for r in "$@"; do case " $SETTINGS_MODELS " in *" ${r%:*} "*) echo $r ;; esac; done
}
AREX_ROWS=$(pick $AREX_ROWS); STEP_ROWS=$(pick $STEP_ROWS); CAB_MODELS=$(pick $CAB_MODELS)
TELE_ROWS=$(pick $TELE_ROWS); TELE_GC_ROWS=$(pick $TELE_GC_ROWS)
TRAJ_MODELS=$(pick uvp icfm otcfm)
CFG="--cfg 1.5 --center cfg"
GG="--gg 0.1 --gg-interval 0.1,0.7"
FIRST=$SEEDSETS
has() {   # this is the part (deis: on the unconditional EDM model only; unipc: on SiT only)
    if [ $1 = deis ] && [ -z "$(pick uvp)" ]; then return 1; fi
    if [ $1 = unipc ] && [ -z "$(pick sit)" ]; then return 1; fi
    [ $SETTINGS_PARTS = $1 ]
}
list() { echo "$*" | tr ' ' ','; }

# setup MODEL [BUDGETS]: options, reference, budgets, held-out seeds, selection prefix and run directory of one model
setup() {
    case $1 in
        uvp|cvp|icfm|otcfm)
            REF=refs/cifar10.pt; ST="--stats stats/cifar10.pt"; P=$PROF/cifar10_$1; R=$RUNS/cifar10/$1
            B=$NFES; HELD=$SELSEEDS ;;
        img64)
            REF=refs/img64.pt; ST="--stats stats/img64.pt"; P=$PROF/img64_s; R=$RUNS/img64/s
            B=$NFES_LARGE; HELD=$SELSEEDS_LARGE ;;
        sit)
            REF=refs/in256.pt; ST="--stats stats/in256_latents.pt"; P=$PROF/sit; R=$RUNS/sit256/nog
            B=$NFES_LARGE; HELD=$SELSEEDS_LARGE ;;
    esac
    B=${2:-$B}
    CABGRID=""                                           # CAB: its own grid on the EDM models, uniform t on flow models
    case $1 in
        uvp)   MODEL="--model edm-cifar10-uncond-vp"; CABGRID="--grid cab_edm" ;;
        cvp)   MODEL="--model edm-cifar10-cond-vp"; CABGRID="--grid cab_edm" ;;
        icfm)  MODEL="--model cfm-cifar10-icfm" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm" ;;
        img64) MODEL="--model edm2-img64-s"; CABGRID="--grid cab_edm" ;;
        sit)   MODEL="--model sit-xl2-256" ;;
    esac
    need $REF ${ST#--stats }
    SEL="python scripts/select_rho.py --nfes $(list $B) --sel-seeds $HELD --ref $REF $MODEL $ST"
}

# arex_row MODEL:ROW: setup, and options, profile, rho selection and run name of one AREX row
arex_row() {
    sc=${1#*:}
    case $1 in
        uvp:ab2) setup uvp "$SEL_NFES" ;;
        *:gg)    setup ${1%:*} "$NFES_LARGE" ;;
        *)       setup ${1%:*} ;;
    esac
    PR=$P.pt; RHO=${P}_rho_$sc.json; AREX="--solver arex --arex-scheme $sc"; NAME=arex-$sc-steps
    if [ $sc = gg ]; then
        PR=${P}_gg.pt; RHO=${P}_gg_rho_ab2.json; AREX="$GG --solver arex --arex-scheme ab2"; NAME=arex-ab2-steps+gg
    fi
    AREX="$AREX --profile $PR"
}

selected() { [ -f "$1" ] || [ "${DRY:-0}" = 1 ]; }        # the selection has run

# changed FILE POSITION VALUE: the budgets whose selected parameter differs from VALUE (before the selection has run,
# as with DRY=1: all budgets)
changed() {
    if [ ! -f "$1" ]; then echo $B; return 0; fi
    python -c "
import json, sys
best = json.load(open(sys.argv[1]))['best']
pick = lambda b: (b if isinstance(b, list) else [b])[int(sys.argv[2])]
print(*[n for n, b in best.items() if pick(b) != float(sys.argv[3])])" "$1" "$2" "$3"
}

# seedsets MODEL:ROW:NFE: three sets for the rows whose present setting has three, else the first set
seedsets() {
    case $1 in
        uvp:ab?:5|uvp:ab?:10|uvp:gc:5|uvp:gc:10|uvp:tele:5|uvp:tele:10|img64:ab2:10|img64:cab:10|sit:unipc:5|sit:unipc:10)
            echo "$FIRST $SEEDSETS_EXTRA" ;;
        *) echo "$FIRST" ;;
    esac
}

# steps_names / steps_values SOLVER: parameters of its selection and their new values (uniform logSNR is the default of
# DPM-Solver++ and UniPC already)
steps_names() { if [ $1 = unipc ]; then echo grid_choice,variant,gc_rank; else echo grid_choice,gc_rank; fi; }
steps_values() {
    case $1 in
        unipc)   echo "2;1,2;$GC_RANKS" ;;
        dpmpp?m) echo "2;$GC_RANKS" ;;
        *)       echo "1,2;$GC_RANKS" ;;
    esac
}

# tele_names / tele_values SOLVER: parameters of the teleportation selections
tele_names() { if [ $1 = unipc ]; then echo teleport,variant; else echo teleport; fi; }
tele_values() { if [ $1 = unipc ]; then echo "$TELE_LEVELS;1,2"; else echo "$TELE_LEVELS"; fi; }

# ---- DEIS alone with four nodes, and all selections
jobs_begin baseline_settings_${SETTINGS_PARTS}_sel
if has tele; then
    for row in $TELE_ROWS; do
        setup ${row%:*}; s=${row#*:}
        raw "[ -f ${P}_tele_$s.json ] || $SEL --solver $s --param $(tele_names $s) --values '$(tele_values $s)'" \
            "--out ${P}_tele_$s.json"
    done
    for row in $TELE_GC_ROWS; do
        setup ${row%:*}; s=${row#*:}
        raw "[ -f ${P}_tele_gcrank_$s.json ] || python scripts/select_rho.py --nfes $(list $B)" \
            "--sel-seeds ${RSELSEEDS:-1000000-1002499} --ref $REF $MODEL $ST --solver $s --gc" \
            "--param $(tele_names $s),gc_rank --values '$(tele_values $s);$GC_RANKS' --out ${P}_tele_gcrank_$s.json"
    done
fi
if has deis; then
    setup uvp
    for n in $B; do
        job $REF $R/deis-tab3_nfe$n $MODEL $ST --solver deis --order 4 --nfe $n
    done
    HELD=${RSELSEEDS:-1000000-1002499}                   # the held-out seeds of the other GC-R selections
    raw "python scripts/select_rho.py --nfes $(list $B) --sel-seeds $HELD --ref $REF $MODEL $ST" \
        "--solver deis --order 4 --gc --param gc_rank --values=$GC_RANKS --extend --out ${P}_gcrank_deis-tab3.json"
fi
if has arex; then
    for row in $AREX_ROWS; do
        arex_row $row
        need $PR $RHO
        raw "[ -f ${P}_newsteps_$sc.json ] || $SEL $AREX" \
            "--param grid_choice,arex_rho --values '1,2;0.05,0.1,0.2,0.35,0.5' --out ${P}_newsteps_$sc.json"
    done
fi
if has steps; then
    for row in $STEP_ROWS; do
        setup ${row%:*}; s=${row#*:}
        need ${P}_gcrank_$s.json
        raw "[ -f ${P}_newsteps_$s.json ] || python scripts/select_rho.py --nfes $(list $B)" \
            "--sel-seeds ${RSELSEEDS:-1000000-1002499} --ref $REF $MODEL $ST --solver $s --gc" \
            "--param $(steps_names $s) --values '$(steps_values $s)' --out ${P}_newsteps_$s.json"
    done
fi
if has cab; then
    for m in $CAB_MODELS; do
        setup $m
        raw "[ -f ${P}_cab.json ] || $SEL --solver cab $CABGRID --param order --values 2,3 --out ${P}_cab.json"
    done
fi
if has unipc; then
    setup sit
    for row in $UNIPC_ROWS; do
        f=${P}_${row%:*}
        need ${f}_gcrank_unipc.json
        raw "[ -f ${f}_order2_unipc.json ] || python scripts/select_rho.py --nfes ${row#*:} --sel-seeds $HELD" \
            "--ref $REF $MODEL $ST $CFG --solver unipc --order 2 --gc" \
            "--param variant,gc_rank --values '1,2;$GC_RANKS' --out ${f}_order2_unipc.json"
    done
fi
jobs_run || exit 1
if has arex; then
    for row in $AREX_ROWS; do                            # the rho = 7 candidates are those of the AREX selections
        arex_row $row
        now python scripts/merge_sel.py ${P}_steps_$sc.json --params grid_choice,arex_rho \
            --add $RHO grid_choice=0 --add ${P}_newsteps_$sc.json
    done
fi
if has steps; then
    for row in $STEP_ROWS; do                            # the default steps are those of the GC-R selections
        setup ${row%:*}; s=${row#*:}
        MERGE="--params $(steps_names $s) --add ${P}_gcrank_$s.json grid_choice=0 --add ${P}_newsteps_$s.json"
        now python scripts/merge_sel.py ${P}_steps_$s.json $MERGE
        now python scripts/merge_sel.py ${P}_steps_${s}_alone.json $MERGE --keep gc_rank=-1
    done
fi
if has unipc; then
    setup sit
    for row in $UNIPC_ROWS; do
        f=${P}_${row%:*}
        MERGE="--params order,variant,gc_rank --add ${f}_gcrank_unipc.json order=3 --add ${f}_order2_unipc.json order=2"
        now python scripts/merge_sel.py ${f}_order_unipc.json $MERGE
        now python scripts/merge_sel.py ${f}_order_unipc_alone.json $MERGE --keep gc_rank=-1
    done
fi
if [ "${DRY:-0}" != 1 ]; then
    {
        for f in $PROF/*_tele_*.json $PROF/*_cab.json $PROF/cifar10_uvp_gcrank_deis-tab3.json $PROF/*_steps_*.json \
                $PROF/*_order_*.json; do
            if [ -f $f ]; then
                python -c "
import json, sys
d = json.load(open(sys.argv[1])); print(sys.argv[1], d['param'], d['best'])" $f
            fi
        done
    } | tee results/baseline_settings_$TAG.txt
fi

# ---- 50k runs that the selections ask for
jobs_begin baseline_settings_$SETTINGS_PARTS
if has tele; then
    for row in $TELE_ROWS; do
        setup ${row%:*}; s=${row#*:}
        for n in $B; do
            SEEDSETS=$(seedsets ${row%:*}:tele:$n)
            job $REF $R/tele+${s}_nfe$n $MODEL $ST --solver $s --nfe $n --select-from ${P}_tele_$s.json
        done
    done
    for row in $TELE_GC_ROWS; do
        setup ${row%:*}; s=${row#*:}
        for n in $B; do
            SEEDSETS=$(seedsets ${row%:*}:tele:$n)
            job $REF $R/tele+$s+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc \
                --select-from ${P}_tele_gcrank_$s.json
        done
    done
fi
if has deis; then
    setup uvp; SEEDSETS=$FIRST
    for n in $B; do
        job $REF $R/deis-tab3+gc_nfe$n      $MODEL $ST --solver deis --order 4 --nfe $n --gc
        job $REF $R/deis-tab3+gc-rsel_nfe$n $MODEL $ST --solver deis --order 4 --nfe $n --gc \
            --select-from ${P}_gcrank_deis-tab3.json
    done
fi
if has arex; then
    for row in $AREX_ROWS; do
        arex_row $row
        for n in $(changed ${P}_steps_$sc.json 0 0); do
            SEEDSETS=$(seedsets $row:$n)
            job $REF $R/${NAME}_nfe$n $MODEL $ST $AREX --nfe $n --select-from ${P}_steps_$sc.json
        done
    done
fi
if has steps; then
    for row in $STEP_ROWS; do
        m=${row%:*}; s=${row#*:}
        setup $m
        for n in $(changed ${P}_steps_$s.json 0 0); do
            SEEDSETS=$(seedsets $m:gc:$n)
            job $REF $R/$s-steps+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc --select-from ${P}_steps_$s.json
        done
        for n in $(changed ${P}_steps_${s}_alone.json 0 0); do
            SEEDSETS=$FIRST
            job $REF $R/$s-steps_nfe$n $MODEL $ST --solver $s --nfe $n --gc --select-from ${P}_steps_${s}_alone.json
        done
    done
fi
if has cab; then
    for m in $CAB_MODELS; do
        setup $m
        budgets=$(changed ${P}_cab.json 0 2)
        if [ $m = cvp ]; then                            # both orders, next to the published values
            budgets=$B; SEEDSETS=$FIRST
            for n in $B; do job $REF $R/cab_nfe$n $MODEL $ST --solver cab --nfe $n $CABGRID; done
        fi
        for n in $budgets; do
            SEEDSETS=$(seedsets $m:cab:$n)
            job $REF $R/cab3_nfe$n $MODEL $ST --solver cab --order 3 --nfe $n $CABGRID
        done
    done
fi
if has unipc; then
    for row in $UNIPC_ROWS; do
        setup sit "$(echo ${row#*:} | tr ',' ' ')"
        f=${P}_${row%:*}; R=$RUNS/sit256/cfg1.5; U="$MODEL $ST $CFG --solver unipc --gc"
        for n in $(changed ${f}_order_unipc_alone.json 0 3); do
            SEEDSETS=$(seedsets sit:unipc:$n)
            job $REF $R/unipc-o2_nfe$n $U --nfe $n --select-from ${f}_order_unipc_alone.json
        done
        for n in $(changed ${f}_order_unipc.json 0 3); do
            SEEDSETS=$(seedsets sit:unipc:$n)
            job $REF $R/unipc-o2+gc-rsel_nfe$n $U --nfe $n --select-from ${f}_order_unipc.json
        done
    done
fi
if has traj; then
    for m in $TRAJ_MODELS; do
        setup $m
        TR=$RUNS/traj/cifar10_$m
        need $PROF/traj_ref_cifar10_$m.pt
        T="python scripts/traj_error.py $MODEL $ST --seeds ${TRAJ_SEEDS:-2000000-2001999} --skip-existing"
        T="$T --ref-cache $PROF/traj_ref_cifar10_$m.pt"
        A="$T --profile $P.pt --solver arex --arex-scheme"
        RHO=${P}_rho_ab3.json; [ $m = icfm ] && RHO=${P}_main_rho_ab3.json
        need $RHO
        for n in $B; do
            raw "$A ab3 --nfe $n --arex-rho-from $RHO --out $TR/arex-ab3_nfe$n.json"
            [ $m = uvp ] || continue
            for sc in ab2 ab3; do
                f=${P}_steps_$sc.json
                if selected $f; then raw "$A $sc --nfe $n --select-from $f --out $TR/arex-$sc-steps_nfe$n.json"; fi
            done
            for s in dpmpp2m dpmpp3m unipc deis ipndm; do
                f=${P}_steps_$s.json
                if selected $f; then
                    raw "$T --solver $s --nfe $n --gc --select-from $f --out $TR/$s-steps+gc-rsel_nfe$n.json"
                fi
            done
        done
    done
fi
jobs_run || exit 1
collect cifar10 $RUNS/cifar10
if has arex || has steps || has cab || has tele; then collect img64 $RUNS/img64; fi
if has cab || has unipc || has tele; then collect sit256 $RUNS/sit256; fi
if [ "${DRY:-0}" != 1 ] && [ -f results/cifar10_$TAG.csv ]; then       # next to the published values of these models
    python scripts/compare_published.py results/cifar10_$TAG.csv --table settings | tee -a results/baseline_settings_$TAG.txt
fi
if has traj && [ "${DRY:-0}" != 1 ]; then
    python scripts/collect_traj.py $RUNS/traj --csv results/traj_cifar10_$TAG.csv | tee results/traj_cifar10_$TAG.md
fi
