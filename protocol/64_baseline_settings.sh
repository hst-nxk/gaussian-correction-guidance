#!/usr/bin/env bash
# Settings that the scripts above keep at one value, examined like the other parameters: FID on the held-out seeds, then
# 50k runs where the choice changes.
#   deis  DEIS with four nodes on the unconditional EDM model of CIFAR-10: alone, with GC and with GC-R.  The solver
#         option --order counts nodes.  The scripts above use three (tAB2 of Zhang & Chen, third order like
#         DPM-Solver++(3M) and UniPC); the diff-sampler README reports four (tAB3).  Its FIDs on this model at
#         4 / 5 / 6 / 8 / 10 NFE are 25.66 / 14.39 / 9.40 / 5.55 / 4.09.
#   arex  time steps of AREX on the EDM and EDM2 models.  Its authors use steps uniform in flow time on flow models and
#         report no EDM results; the scripts above run it on EDM's rho = 7 steps.  Here uniform logSNR steps and
#         uniform flow-time steps join the candidates, jointly with the node position rho, as for aDDIM and CAS.
#   steps the same choice of time steps for the multistep solvers on these models, alone and with GC-R (jointly with R):
#         the default steps of each solver, uniform logSNR and uniform flow-time steps.
#   cab   order 2 or 3 of CAB on every model where it runs (the scripts above use order 2; gamma = 0.9 in both).
# The selections run first and are printed to results/baseline_settings_<TAG>.txt.  A choice that stays as it was needs
# no new run; the others run under a new name (arex-ab2-steps, unipc-steps, unipc-steps+gc-rsel, cab3, ...), with the
# seed sets of the row they stand beside.  Finished work is skipped, so the script can be stopped and started again.
#   SETTINGS_PARTS (default "deis arex steps cab") restricts the parts, SETTINGS_MODELS (default "uvp cvp img64 icfm
#   otcfm sit") the models; SETTINGS_MODELS=uvp first gives the unconditional EDM model of CIFAR-10.
#   One free RTX 4090: about 11 h for all selections (4 h for uvp), then up to 34 h if every choice changes (16 h for uvp).
#   DRY=1 bash protocol/64_baseline_settings.sh ;  bash protocol/64_baseline_settings.sh
# With DRY=1 the second job file lists every run that could be needed.
source "$(dirname "$0")/lib.sh"
SETTINGS_PARTS=${SETTINGS_PARTS:-"deis arex steps cab"}
AREX_ROWS="uvp:ab3 cvp:ab3 img64:ab2 uvp:ab2 cvp:ab2 img64:ab3"
STEP_ROWS="uvp:unipc uvp:deis uvp:ipndm uvp:dpmpp3m uvp:dpmpp2m img64:unipc img64:ipndm img64:dpmpp3m img64:deis"
STEP_ROWS="$STEP_ROWS img64:dpmpp2m cvp:unipc cvp:deis cvp:ipndm cvp:dpmpp2m"
CAB_MODELS="uvp icfm otcfm img64 sit"
SETTINGS_MODELS=${SETTINGS_MODELS:-"uvp cvp img64 icfm otcfm sit"}
pick() {   # the rows (MODEL or MODEL:ROW) whose model is in SETTINGS_MODELS
    local r
    for r in "$@"; do case " $SETTINGS_MODELS " in *" ${r%:*} "*) echo $r ;; esac; done
}
AREX_ROWS=$(pick $AREX_ROWS); STEP_ROWS=$(pick $STEP_ROWS); CAB_MODELS=$(pick $CAB_MODELS)
FIRST=$SEEDSETS
has() {   # the part is wanted (DEIS with four nodes: on the unconditional EDM model only)
    if [ $1 = deis ] && [ -z "$(pick uvp)" ]; then return 1; fi
    case " $SETTINGS_PARTS " in *" $1 "*) return 0 ;; esac
    return 1
}
list() { echo "$*" | tr ' ' ','; }

# setup MODEL: options, reference, budgets, held-out seeds, selection prefix and run directory of one model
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
    CABGRID=""                                           # CAB: its own grid on the EDM models, uniform t on flow models
    case $1 in
        uvp)   MODEL="--model edm-cifar10-uncond-vp"; CABGRID="--grid cab_edm" ;;
        cvp)   MODEL="--model edm-cifar10-cond-vp" ;;
        icfm)  MODEL="--model cfm-cifar10-icfm" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm" ;;
        img64) MODEL="--model edm2-img64-s"; CABGRID="--grid cab_edm" ;;
        sit)   MODEL="--model sit-xl2-256" ;;
    esac
    need $REF ${ST#--stats }
    SEL="python scripts/select_rho.py --nfes $(list $B) --sel-seeds $HELD --ref $REF $MODEL $ST"
}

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
        uvp:ab?:5|uvp:ab?:10|uvp:gc:5|uvp:gc:10|img64:ab2:10|img64:cab:10) echo "$FIRST $SEEDSETS_EXTRA" ;;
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

# ---- DEIS alone with four nodes, and all selections
jobs_begin baseline_settings_sel
if has deis; then
    setup uvp
    for n in $B; do
        job $REF $R/deis-tab3_nfe$n $MODEL $ST --solver deis --order 4 --nfe $n
    done
    HELD=${RSELSEEDS:-1000000-1002499}                   # the held-out seeds of the other GC-R selections
    raw "python scripts/select_rho.py --nfes $(list $B) --sel-seeds $HELD --ref $REF $MODEL $ST --solver deis --order 4" \
        "--gc --param gc_rank --values=$GC_RANKS --extend --out ${P}_gcrank_deis-tab3.json"
fi
if has arex; then
    for row in $AREX_ROWS; do
        setup ${row%:*}; sc=${row#*:}
        need $P.pt ${P}_rho_$sc.json
        raw "[ -f ${P}_newsteps_$sc.json ] || $SEL --solver arex --arex-scheme $sc --profile $P.pt" \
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
jobs_run || exit 1
if has arex; then
    for row in $AREX_ROWS; do                            # the rho = 7 candidates are those of the AREX selections
        setup ${row%:*}; sc=${row#*:}
        now python scripts/merge_sel.py ${P}_steps_$sc.json --params grid_choice,arex_rho \
            --add ${P}_rho_$sc.json grid_choice=0 --add ${P}_newsteps_$sc.json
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
if [ "${DRY:-0}" != 1 ]; then
    {
        if has deis; then
            setup uvp
            python -c "
import json, sys
for n, p in ((4, 25.66), (5, 14.39), (6, 9.40), (8, 5.55), (10, 4.09)):
    try:
        fid = json.load(open(f'{sys.argv[1]}/deis-tab3_nfe{n}/s0/metrics.json'))['fid']
    except FileNotFoundError:
        continue
    print(f'DEIS with four nodes, {n} NFE: FID {fid:.2f}, diff-sampler README {p:.2f}, difference {fid - p:+.2f}')" $R
        fi
        for f in $PROF/cifar10_uvp_gcrank_deis-tab3.json $PROF/*_steps_*.json $PROF/*_cab.json; do
            if [ -f $f ]; then
                python -c "import json, sys; d = json.load(open(sys.argv[1])); print(sys.argv[1], d['param'], d['best'])" $f
            fi
        done
    } | tee results/baseline_settings_$TAG.txt
fi

# ---- 50k runs that the selections ask for
jobs_begin baseline_settings
if has deis; then
    setup uvp
    for n in $B; do
        job $REF $R/deis-tab3+gc_nfe$n      $MODEL $ST --solver deis --order 4 --nfe $n --gc
        job $REF $R/deis-tab3+gc-rsel_nfe$n $MODEL $ST --solver deis --order 4 --nfe $n --gc \
            --select-from ${P}_gcrank_deis-tab3.json
    done
fi
if has arex; then
    for row in $AREX_ROWS; do
        m=${row%:*}; sc=${row#*:}
        setup $m
        for n in $(changed ${P}_steps_$sc.json 0 0); do
            SEEDSETS=$(seedsets $m:$sc:$n)
            job $REF $R/arex-$sc-steps_nfe$n $MODEL $ST --solver arex --arex-scheme $sc --nfe $n --profile $P.pt \
                --select-from ${P}_steps_$sc.json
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
        for n in $(changed ${P}_cab.json 0 2); do
            SEEDSETS=$(seedsets $m:cab:$n)
            job $REF $R/cab3_nfe$n $MODEL $ST --solver cab --order 3 --nfe $n $CABGRID
        done
    done
fi
jobs_run || exit 1
collect cifar10 $RUNS/cifar10
if has arex || has steps || has cab; then collect img64 $RUNS/img64; fi
if has cab; then collect sit256 $RUNS/sit256; fi
