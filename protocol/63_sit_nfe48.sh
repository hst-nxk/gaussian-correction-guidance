#!/usr/bin/env bash
# UniPC alone and with GC-R on SiT-XL/2 with CFG 1.5 at 4 and 8 NFE: the budgets at which the AREX paper (ICLR 2027,
# Table 2) reports the FID of its samplers on this model (50k samples, ADM reference batch), so that our rows can stand
# beside its published ones.  Published FID at 4 / 8 NFE:
#   DPM-Solver++ 31.37 / 4.20   UniPC 22.08 / 3.57     A-FloPS 20.74 / 3.34        STORK-4 12.59 / 3.98
#   CAB 12.37 / 4.04            DPM-Solver-v3 9.77 / 3.07
#   AREX-C-AB3 8.18 / 3.02 (self-sample moments), 9.52 / 2.97 (training-set moments)
# The "check" part of protocol/62 runs our AREX-C-AB3 at these budgets and shows whether the two pipelines agree; base
# UniPC here is a second check.
# Selection as at 5 and 10 NFE (protocol/02): R jointly with the UniPC variant, by FID on the 2.5k held-out seeds.
# Base UniPC takes the better variant among the candidates without GC of that selection (scripts/restrict_sel.py, no
# new evaluations; at 5 and 10 NFE this rule gives the variant used there).  Then one 50k run each on the evaluation
# seeds (SEEDSETS_LARGE).  Finished work is skipped.  About 3.5 h on one RTX 4090.
#   DRY=1 bash protocol/63_sit_nfe48.sh ;  bash protocol/63_sit_nfe48.sh
source "$(dirname "$0")/lib.sh"
BUDGETS="4 8"
SEEDSETS=$SEEDSETS_LARGE
REF=refs/in256.pt
ST="--stats stats/in256_latents.pt"
CFG="--cfg 1.5 --center cfg"
MODEL="--model sit-xl2-256"
P=$PROF/sit_cfg1.5_nfe48
R=$RUNS/sit256/cfg1.5
need $REF stats/in256_latents.pt

jobs_begin sit_nfe48_sel
RSEL="python scripts/select_rho.py --nfes ${BUDGETS// /,} --sel-seeds $SELSEEDS_LARGE --ref $REF $ST"
gc_rank_jobs "$MODEL $CFG" $P unipc
jobs_run || exit 1
now python scripts/restrict_sel.py ${P}_gcrank_unipc.json ${P}_unipc.json --fix gc_rank=-1
if [ "${DRY:-0}" != 1 ]; then
    for f in ${P}_unipc.json ${P}_gcrank_unipc.json; do
        echo "$f: variant,gc_rank $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" $f)"
    done | tee results/sit_nfe48_selected_$TAG.txt
fi

jobs_begin sit_nfe48
for n in $BUDGETS; do
    job $REF $R/unipc_nfe$n         $MODEL $ST $CFG --solver unipc --nfe $n --select-from ${P}_unipc.json
    job $REF $R/unipc+gc-rsel_nfe$n $MODEL $ST $CFG --solver unipc --nfe $n --gc --select-from ${P}_gcrank_unipc.json
done
jobs_run || exit 1
collect sit256 $RUNS/sit256
