#!/usr/bin/env bash
# Text-to-image: SANA-0.6B at 512 x 512 (d = 8192) with CFG 4.5 on MJHQ-30K, in the setting of the AREX paper (Lin et
# al., 2026, Section 4.3 and Appendix E): the time steps of the released pipeline, every selection on the first 1,000
# prompts, FID of the SANA toolkit on the other 29,000 prompts against the images of these prompts.
#   dpmpp2m, unipc       DPM-Solver++(2M), the scheduler of the pipeline, and UniPC with its configuration (order 2)
#   ...+gc-rsel, ...+gc  with GC-R (R selected on the first 1,000 prompts) and with full GC
#   arex-ab2, arex-ab3   AREX-C with its residual profile and rho = 0.35, which its authors selected on these prompts
# There are no training images to fit a Gaussian to, so it comes from the model itself, as in the AREX paper: mean and
# within-prompt covariance of 50,000 self-samples (2,000 synthetic prompts, none of MJHQ-30K, 20 NFE).  GC and AREX-C
# use the same Gaussian and the same center, m1 + alpha (x1_hat - m1) from the sample's own first network evaluation.
#
# Steps, each skipped when its output exists, so that the script can be stopped and started again with the same command
# (the self-samples and the selection of R go on where they stopped):
#   1. text embeddings; scripts/sana_check.py: the model and both solvers against SanaPipeline; reference statistics
#   2. a rehearsal of steps 3 to 5 with 250 prompts at 4 NFE (tag quick, about half an hour; REHEARSAL=0 skips it)
#   3. self-samples, Gaussian, alpha and residual profile
#   4. held-out FIDs of AREX-C at 4 and 8 NFE next to its published ones (Table 9 of the paper): the script stops if
#      they differ by more than SANA_TOL (5) percent at rho = 0.35; then R of GC-R
#   5. the runs on 29,000 prompts, one budget after the other: SANA_NFES (4 5 6 8 10), then SANA_NFES_MORE (7 9), then
#      full GC.  results/sana_<TAG>.md and results/sana_vs_published_<TAG>.md are written after every budget.
# Needs: bash download_checkpoints.sh sana.  Estimated 2.5 to 3 days on one RTX 4090, of which the budgets 4 5 6 8 10
# without full GC take 1.5.
#   DRY=1 bash protocol/65_sana.sh ;  bash protocol/65_sana.sh
source "$(dirname "$0")/lib.sh"
trap 'exit 130' INT TERM
CK=ckpt/sana-600m-512
need $CK/transformer/diffusion_pytorch_model.safetensors $CK/vae/diffusion_pytorch_model.safetensors \
    $CK/text_encoder/model-00002-of-00002.safetensors $CK/tokenizer/tokenizer.json \
    ckpt/pt_inception-2015-12-05-6726825d.pth data/mjhq/meta_data.json data/mjhq/mjhq30k_imgs.zip
METRICS=${SANA_METRICS:-inception-pt,dinov2}
if [ "${QUICK:-0}" = 1 ]; then
    SANA_NFES=4; SANA_NFES_MORE=""; CHECK_NFES=4
    HELD=0-249; EVAL=1000-1249; PER_PROMPT=2; SELF_NFE=8; PHI=512-761
elif [ "${DRY:-0}" != 1 ] && [ "${REHEARSAL:-1}" = 1 ]; then
    if ! QUICK=1 TAG=quick RUNS="" PROF="" bash "$ROOT/protocol/65_sana.sh"; then
        echo "the rehearsal failed, so the study does not start (logs/sana_*_quick)" >&2
        exit 1
    fi
fi
SANA_NFES=${SANA_NFES:-"4 5 6 8 10"}
SANA_NFES_MORE=${SANA_NFES_MORE-"7 9"}
CHECK_NFES=${CHECK_NFES:-"4 8"}
HELD=${HELD:-0-999}                      # prompts of the selections
EVAL=${EVAL:-1000-29999}                 # prompts of the runs
PER_PROMPT=${PER_PROMPT:-25}             # self-samples per synthetic prompt
SELF_NFE=${SELF_NFE:-20}
PHI=${PHI:-512-1535}                     # synthetic prompts of the residual profile
list() { echo "$*" | tr ' ' ','; }

P=$PROF/sana
R=$RUNS/sana512
LATENTS=stats/sana_self_latents_$TAG.pt
STATS=stats/sana_self_$TAG.pt
FIELD="--model sana-600m-512 --cfg 4.5 --cfg-channels 0"
MJHQ="$FIELD --prompts data/sana/mjhq"
TEMPLATES="$FIELD --prompts data/sana/templates"
GAUSS="--stats $STATS --profile $P.pt --center alpha"
AREX="--solver arex --arex-center alpha"
opts() { if [ $1 = unipc ]; then echo "--solver unipc --order 2 --variant bh2"; else echo "--solver $1"; fi; }

# ---- 1. text embeddings, check against the pipeline, reference statistics (shared by the rehearsal and the study)
jobs_begin sana_data
raw "( [ -f data/sana/mjhq/meta.json ] || python scripts/sana_text.py --prompts mjhq --out data/sana/mjhq )" \
    "&& ( [ -f data/sana/templates/meta.json ]" \
    "|| python scripts/sana_text.py --prompts templates --out data/sana/templates )" \
    "&& ( [ -f results/sana_check.txt ] || ( set -o pipefail; python scripts/sana_check.py" \
    "| tee results/sana_check.part && mv results/sana_check.part results/sana_check.txt ) )"
raw "[ -f refs/mjhq_eval.pt ] || python scripts/sana_refs.py --metrics $METRICS --split 1000" \
    "--out-sel refs/mjhq_sel.pt --out-eval refs/mjhq_eval.pt"
jobs_run || exit 1

# ---- 3. self-samples of the guided model, their moments, alpha and residual profile
jobs_begin sana_moments
raw "( [ -f $LATENTS ] || python scripts/self_sample.py $TEMPLATES --solver dpmpp2m --nfe $SELF_NFE --batch $BATCH" \
    "--per-class $PER_PROMPT --seed0 900000 --out $LATENTS )" \
    "&& ( [ -f $STATS ] || python scripts/fit_gaussian.py --latents $LATENTS --no-dct --out $STATS )" \
    "&& ( [ -f $P.pt ] || python scripts/sana_profile.py $TEMPLATES --stats $STATS --batch $BATCH" \
    "--phi-prompts $PHI --out $P.pt )"
jobs_run || exit 1

# ---- 4. the first 1,000 prompts: AREX-C next to its published FIDs, then R of GC-R
SEL="python scripts/select_rho.py --detector inception-pt --ref refs/mjhq_sel.pt --sel-seeds $HELD --batch $BATCH"
SEL="$SEL $MJHQ $GAUSS"
RHOS="${P}_rho_ab2.json ${P}_rho_ab3.json"
jobs_begin sana_arex_check
for sc in ab2 ab3; do
    raw "[ -f ${P}_rho_$sc.json ] || $SEL $AREX --arex-scheme $sc --nfes $(list $CHECK_NFES) --rhos 0.2,0.35,0.5" \
        "--out ${P}_rho_$sc.json"
done
jobs_run || exit 1
if [ "${DRY:-0}" != 1 ] && [ "${QUICK:-0}" != 1 ]; then
    CMP=results/sana_arex_check_$TAG.md
    if ! python scripts/compare_published.py $RHOS --table sana --tolerance "${SANA_TOL:-5}" --tolerance-for rho=0.35 \
            | tee $CMP; then
        echo "AREX-C does not reproduce its published held-out FIDs ($CMP)" >&2
        exit 1
    fi
fi
jobs_begin sana_sel
for s in dpmpp2m unipc; do
    raw "$SEL $(opts $s) --gc --nfes $(list $SANA_NFES $SANA_NFES_MORE) --param gc_rank --values=$GC_RANKS --extend" \
        "--out ${P}_gcrank_$s.json"
done
jobs_run || exit 1
if [ "${DRY:-0}" != 1 ]; then
    for s in dpmpp2m unipc; do
        python -c "
import json, sys
best = json.load(open(sys.argv[1]))['best']
print('R/d selected for', sys.argv[2], 'per NFE (-1: no GC, 0: all directions):', best)" ${P}_gcrank_$s.json $s
    done | tee results/sana_selected_$TAG.txt
fi
rank() {   # the selected R/d of one solver and budget (before the selection has run, as with DRY=1: 0.1 for any)
    if [ ! -f ${P}_gcrank_$1.json ]; then echo 0.1; return 0; fi
    python -c "import json, sys; print('%g' % json.load(open(sys.argv[1]))['best'][sys.argv[2]])" ${P}_gcrank_$1.json $2
}

# ---- 5. the runs
run() {   # NAME NFE OPTIONS...
    local dir=$R/$1_nfe$2/s0 n=$2
    shift 2
    raw "python scripts/sample.py --seeds $EVAL --batch $BATCH --metrics $METRICS --timing --save-grid 16" \
        "--skip-existing --out $dir $MJHQ --nfe $n $* && python scripts/evaluate.py --runs $dir --ref refs/mjhq_eval.pt"
}
rows() {   # NFE: a solver with GC-R, unless the selection is the solver alone (R = 0)
    local s
    for s in dpmpp2m unipc; do
        run $s $1 $(opts $s)
        if [ $(rank $s $1) != -1 ]; then
            run $s+gc-rsel $1 $(opts $s) $GAUSS --gc --select-from ${P}_gcrank_$s.json
        fi
        if [ $s = dpmpp2m ]; then run arex-ab2 $1 $AREX --arex-scheme ab2 --arex-rho 0.35 $GAUSS; fi
    done
    run arex-ab3 $1 $AREX --arex-scheme ab3 --arex-rho 0.35 $GAUSS
}
failed=""
budget() {   # NAME: run the jobs, then write the tables of everything finished so far
    jobs_run || failed="$failed $1"
    if [ "${DRY:-0}" = 1 ]; then return 0; fi
    collect sana $R
    if [ "${QUICK:-0}" != 1 ]; then
        python scripts/compare_published.py results/sana_$TAG.csv $RHOS --table sana > results/sana_vs_published_$TAG.md
    fi
}
for n in $SANA_NFES $SANA_NFES_MORE; do
    jobs_begin sana_nfe$n
    rows $n
    budget nfe$n
done
jobs_begin sana_full_gc
for n in $SANA_NFES; do
    for s in dpmpp2m unipc; do                           # with all directions selected, GC-R is full GC already
        if [ $(rank $s $n) != 0 ]; then run $s+gc $n $(opts $s) $GAUSS --gc; fi
    done
done
budget full_gc
if [ -n "$failed" ]; then echo "failed jobs in:$failed (the same command runs them again)" >&2; exit 1; fi
