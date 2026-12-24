#!/usr/bin/env bash
# AREX-AB3 on the models where only AREX-AB2 was run: class-conditional EDM on CIFAR-10 and SiT-XL/2, with CFG 1.5
# (AREX-C, both moment estimates) and without guidance.  AREX reports AB3 ahead of AB2 on SiT, so its strongest rule
# has to be in the comparison.  Everything but the scheme is that of the AB2 runs (protocol/00, 02, 10, 30 and 58):
# residual profiles, rho candidates, held-out seeds, evaluation seeds and batch; rho is selected for AB3.
#   cvp    CIFAR-10 class-conditional, NFES (4 5 6 8 10), seed set 0
#   sit    SiT-XL/2 with CFG 1.5, NFES_LARGE (5 10), seed set 0 and then SEEDSETS_EXTRA (1 2), as the AB2 rows
#   nog    SiT-XL/2 without guidance, NFES_LARGE, seed set 0
#   check  SiT-XL/2 with CFG 1.5 at CHECK_NFES (4 8), seed set 0, against the FIDs published for AREX-C-AB3:
#          8.18 and 3.02 with self-sample moments, 9.52 and 2.97 with training-set moments
# The selections run first (rho -> results/arex_ab3_selected_<TAG>.txt), then the 50k runs; the first seed set of every
# part comes before the further ones.  Finished work is skipped.  About 16 h on one RTX 4090, 13 h without "check".
#   AB3_PARTS (default "cvp sit nog check") restricts the parts.
#   DRY=1 bash protocol/62_arex_ab3.sh ;  bash protocol/62_arex_ab3.sh
source "$(dirname "$0")/lib.sh"
AB3_PARTS=${AB3_PARTS:-"cvp sit nog check"}
CHECK_NFES=${CHECK_NFES:-"4 8"}
has() { case " $AB3_PARTS " in *" $1 "*) return 0 ;; esac; return 1; }
list() { echo "$*" | tr ' ' ','; }

AB3="--solver arex --arex-scheme ab3"

# CIFAR-10, class-conditional EDM
CREF=refs/cifar10.pt
CM="--model edm-cifar10-cond-vp --stats stats/cifar10.pt"
CP=$PROF/cifar10_cvp
CR=$RUNS/cifar10/cvp
# SiT-XL/2: training-set moments (without guidance and with CFG 1.5), self-sample moments of the CFG 1.5 model
SREF=refs/in256.pt
SM="--model sit-xl2-256"
ST="--stats stats/in256_latents.pt"
STS="--stats stats/in256_self_cfg1.5_$TAG.pt"
CFG="--cfg 1.5 --center cfg --arex-center alpha"
CFGS="--cfg 1.5 --center class --arex-center alpha"   # self-sample class means are already the guided ones
SP=$PROF/sit
SR=$RUNS/sit256
if has cvp; then need $CREF stats/cifar10.pt $CP.pt; fi
if has nog; then need $SREF stats/in256_latents.pt $SP.pt; fi
if has sit || has check; then
    need $SREF stats/in256_latents.pt stats/in256_self_cfg1.5_$TAG.pt ${SP}_cfg1.5.pt ${SP}_self_cfg1.5.pt
fi

# ---- rho for AB3 on the held-out seeds of the AB2 selections
jobs_begin arex_ab3_sel
CSEL="python scripts/select_rho.py --nfes $(list $NFES) --sel-seeds $SELSEEDS --ref $CREF"
SSEL="python scripts/select_rho.py --sel-seeds $SELSEEDS_LARGE --ref $SREF"
if has cvp; then
    raw "[ -f ${CP}_rho_ab3.json ] || $CSEL $CM $AB3 --profile $CP.pt --out ${CP}_rho_ab3.json"
fi
sit_sel() {   # NFES SUFFIX: both moment estimates with CFG 1.5
    raw "[ -f ${SP}_cfg1.5_rho_ab3$2.json ] || $SSEL --nfes $(list $1) $SM $ST $CFG $AB3 --profile ${SP}_cfg1.5.pt" \
        "--out ${SP}_cfg1.5_rho_ab3$2.json"
    raw "[ -f ${SP}_self_cfg1.5_rho_ab3$2.json ] || $SSEL --nfes $(list $1) $SM $STS $CFGS $AB3" \
        "--profile ${SP}_self_cfg1.5.pt --out ${SP}_self_cfg1.5_rho_ab3$2.json"
}
if has sit; then sit_sel "$NFES_LARGE" ""; fi
if has nog; then
    raw "[ -f ${SP}_rho_ab3.json ] || $SSEL --nfes $(list $NFES_LARGE) $SM $ST $AB3 --profile $SP.pt" \
        "--out ${SP}_rho_ab3.json"
fi
if has check; then sit_sel "$CHECK_NFES" _check; fi
jobs_run || exit 1
if [ "${DRY:-0}" != 1 ]; then
    for f in ${CP}_rho_ab3.json ${SP}_cfg1.5_rho_ab3.json ${SP}_self_cfg1.5_rho_ab3.json ${SP}_rho_ab3.json \
             ${SP}_cfg1.5_rho_ab3_check.json ${SP}_self_cfg1.5_rho_ab3_check.json; do
        if [ -f $f ]; then
            echo "$f: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['rho'])" $f)"
        fi
    done | tee results/arex_ab3_selected_$TAG.txt
fi

# ---- 50k runs
jobs_begin arex_ab3
sit_runs() {   # NFES SUFFIX: both moment estimates with CFG 1.5
    local n
    for n in $1; do
        job $SREF $SR/cfg1.5/arex-c-ab3_nfe$n $SM $ST $CFG $AB3 --nfe $n --profile ${SP}_cfg1.5.pt \
            --arex-rho-from ${SP}_cfg1.5_rho_ab3$2.json
        job $SREF $SR/cfg1.5/arex-c-ab3-self_nfe$n $SM $STS $CFGS $AB3 --nfe $n --profile ${SP}_self_cfg1.5.pt \
            --arex-rho-from ${SP}_self_cfg1.5_rho_ab3$2.json
    done
}
SEEDSETS=0
if has cvp; then
    for n in $NFES; do
        job $CREF $CR/arex-ab3_nfe$n $CM $AB3 --nfe $n --profile $CP.pt --arex-rho-from ${CP}_rho_ab3.json
    done
fi
if has sit; then sit_runs "$NFES_LARGE" ""; fi
if has nog; then
    for n in $NFES_LARGE; do
        job $SREF $SR/nog/arex-ab3_nfe$n $SM $ST $AB3 --nfe $n --profile $SP.pt --arex-rho-from ${SP}_rho_ab3.json
    done
fi
if has check; then sit_runs "$CHECK_NFES" _check; fi
SEEDSETS=$SEEDSETS_EXTRA
if has sit; then sit_runs "$NFES_LARGE" ""; fi
jobs_run || exit 1
if has cvp; then collect cifar10 $RUNS/cifar10; fi
if has sit || has nog || has check; then collect sit256 $SR; fi
