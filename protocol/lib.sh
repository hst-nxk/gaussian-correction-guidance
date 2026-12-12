#!/usr/bin/env bash
# Shared settings of the protocol scripts (sourced, not run).  Every setting can be overridden from the environment:
#   NFES="4 5 6 8 10"         NFE budgets of the main tables (tier 1-2)
#   NFES_HIGH="15 20"         higher budgets for selected rows (tier 3, protocol/40_extend.sh)
#   SEL_NFES="4 5 6 8 10 15 20"  budgets of the CIFAR-10 selections used by tier 3 (UniPC variant, AREX-AB2 rho)
#   SEEDSETS="0"              seed set k = seeds k*NSAMP .. (k+1)*NSAMP-1 (the same noise for every method);
#                             SEEDSETS_LARGE="0" for ImageNet-64 and SiT
#   SEEDSETS_EXTRA="1 2"      further seed sets for the key rows (tier 3), giving mean +- std over three sets
#   LARGE_SOLVERS="dpmpp2m dpmpp3m unipc deis ipndm"  solvers with GC and GC-R on ImageNet-64 and SiT
#   NFES_LARGE="5 10"         NFE budgets on ImageNet-64 and SiT ("4 5 6 8 10" for the full range)
#   NSAMP=50000 BATCH=250     samples per seed set, batch per GPU (ablations: ABL_NSAMP=10000)
#   METRICS=inception,dinov2  feature detectors (FID, IS, precision/recall need inception; FD_DINOv2 needs dinov2)
#   GPUS=0,1,2,3              GPUs of the job queue (default: all visible)
#   DATA=data                 CIFAR-10 directory (downloaded by torchvision)
#   IMAGENET=/path/train      ImageNet training images in class folders (ImageNet-64 and SiT), or
#   IMAGENET_SRC=parquet:/path/train-*.parquet@1281167   the parquet shards of benjamin-paine/imagenet-1k-256x256
#                             (any data.py source spec; @N = number of rows, for random subsets)
#   DRY=1                     write the job files without running them
#   QUICK=1                   pipeline check: NFE 5 and 10, one seed set of 10k samples, 2.5k selection samples
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# downloads of torch.hub (DINOv2) and Hugging Face (SD-VAE, DDPM) stay inside the project, not in a shared ~/.cache
export TORCH_HOME=${TORCH_HOME:-$ROOT/.cache/torch}
export HF_HOME=${HF_HOME:-$ROOT/.cache/huggingface}
# the GPU is shared: let PyTorch grow and release segments instead of caching fragmented blocks (memory layout
# only; the computation and the results are unchanged)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

if [ "${QUICK:-0}" = 1 ]; then
    NFES=${NFES:-"5 10"}
    SEEDSETS=${SEEDSETS:-"0"}
    SEEDSETS_LARGE=${SEEDSETS_LARGE:-"0"}
    NSAMP=${NSAMP:-10000}
    SELSEEDS=${SELSEEDS:-1000000-1002499}
    TAG=${TAG:-quick}
else
    TAG=${TAG:-full}
fi
NFES=${NFES:-"4 5 6 8 10"}
if [ "${QUICK:-0}" = 1 ]; then
    SEL_NFES=${SEL_NFES:-$NFES}
else
    SEL_NFES=${SEL_NFES:-"4 5 6 8 10 15 20"}
fi
NFES_HIGH=${NFES_HIGH:-"15 20"}
SEEDSETS=${SEEDSETS:-"0"}
SEEDSETS_EXTRA=${SEEDSETS_EXTRA:-"1 2"}
LARGE_SOLVERS=${LARGE_SOLVERS:-"dpmpp2m dpmpp3m unipc deis ipndm"}
NFES_LARGE=${NFES_LARGE:-"5 10"}
SEEDSETS_LARGE=${SEEDSETS_LARGE:-"0"}    # ImageNet-64 and SiT (one 50k set; "0 1 2" for three)
SELSEEDS_LARGE=${SELSEEDS_LARGE:-1000000-1002499}   # held-out seeds on ImageNet (2.5k, as AREX on SiT)
NSAMP=${NSAMP:-50000}
BATCH=${BATCH:-250}
METRICS=${METRICS:-inception,dinov2}
SELSEEDS=${SELSEEDS:-1000000-1009999}    # held-out seeds for parameter selection (AREX rho, teleportation, CAS)
DATA=${DATA:-data}
IMAGENET=${IMAGENET:-}
IMAGENET_SRC=${IMAGENET_SRC:-${IMAGENET:+folder:$IMAGENET}}
RUNS=${RUNS:-runs/$TAG}                  # QUICK runs never mix with the full study
PROF=${PROF:-profiles/$TAG}              # AREX profiles and held-out selections of this study
NFE_LIST=$(echo $NFES | tr ' ' ',')
SEL_NFE_LIST=$(echo $SEL_NFES | tr ' ' ',')   # selections that the tier-3 rows also use (UniPC variant, AREX rho)
mkdir -p logs stats refs schedules results "$RUNS" "$PROF"

seed_range() { echo "$(( $1 * NSAMP ))-$(( $1 * NSAMP + NSAMP - 1 ))"; }

need() {   # files that must exist (a warning only with DRY=1)
    local f
    for f in "$@"; do
        if [ ! -e "$f" ]; then
            echo "missing $f (run the preparation script / download_checkpoints.sh first)" >&2
            [ "${DRY:-0}" = 1 ] || exit 1
        fi
    done
}

need_imagenet() {
    local ok=1 pat
    case "$IMAGENET_SRC" in
        folder:*) [ -d "${IMAGENET_SRC#folder:}" ] || ok=0 ;;
        parquet:*) pat=${IMAGENET_SRC#parquet:}; pat=${pat%@*}; compgen -G "$pat" > /dev/null || ok=0 ;;
        "") ok=0 ;;
    esac
    if [ $ok = 0 ]; then
        echo "set IMAGENET=/path/to/imagenet/train (class folders) or IMAGENET_SRC=parquet:<glob>@1281167" >&2
        [ "${DRY:-0}" = 1 ] || exit 1
    fi
}

# held-out selection of the GC rank (GC-R): $1 model args, $2 profile prefix, $3 solvers; needs RSEL and GC_RANKS.
# UniPC selects its variant jointly with the rank.  Candidates R/d: -1 = no GC (R = 0), 0 = all directions (full GC).
# --extend: an existing selection only gains the candidates it lacks (the no-GC candidate was added later).
GC_RANKS=${GC_RANKS:-"-1,0.01,0.03,0.1,0.3,0"}
gc_rank_jobs() {
    local s
    for s in $3; do
        if [ $s = unipc ]; then
            raw "$RSEL $1 --solver $s --gc --param variant,gc_rank --values '1,2;$GC_RANKS' --extend" \
                "--out ${2}_gcrank_$s.json"
        else
            raw "$RSEL $1 --solver $s --gc --param gc_rank --values=$GC_RANKS --extend --out ${2}_gcrank_$s.json"
        fi
    done
}

# now COMMAND...: run a preparation step in this shell (printed only with DRY=1)
now() {
    echo "+ $*"
    if [ "${DRY:-0}" = 1 ]; then return 0; fi
    "$@"
}

JOBS=""
jobs_begin() { JOBS="logs/$1_$TAG.jobs"; : > "$JOBS"; }

# job REF RUN_DIR SAMPLE_OPTIONS...: one queue job per seed set (sample.py, then evaluate.py on that run)
job() {
    local ref=$1 dir=$2 k
    shift 2
    for k in $SEEDSETS; do
        echo "python scripts/sample.py --seeds $(seed_range "$k") --batch $BATCH --metrics $METRICS --timing" \
             "--skip-existing --out $dir/s$k $* && python scripts/evaluate.py --runs $dir/s$k --ref $ref" >> "$JOBS"
    done
}

# raw COMMAND...: one queue job as it is
raw() { echo "$*" >> "$JOBS"; }

# collect NAME DIR: results table of the runs under DIR -> results/NAME_<TAG>.{md,csv}
collect() {
    if [ "${DRY:-0}" = 1 ]; then return 0; fi
    python scripts/collect_results.py "$2" --csv "results/$1_$TAG.csv" | tee "results/$1_$TAG.md"
}

# prefetch: download the detectors / autoencoders once, before parallel jobs share the caches
prefetch() {
    case "$METRICS" in
        *dinov2*) python -c "import torch; torch.hub.load('facebookresearch/dinov2:main', 'dinov2_vitl14', trust_repo=True, verbose=False, skip_validation=True)"                       || echo "warning: DINOv2 prefetch failed (offline and not cached?)" >&2 ;;
    esac
    if grep -q "sit-xl2-256" "$JOBS"; then
        python -c "from diffusers.models import AutoencoderKL; AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse')"             || echo "warning: SD-VAE prefetch failed (offline and not cached?)" >&2
    fi
}

jobs_run() {
    echo "$(grep -c . "$JOBS") jobs in $JOBS"
    if [ "${DRY:-0}" = 1 ]; then return 0; fi
    prefetch
    python scripts/run_queue.py "$JOBS" ${GPUS:+--gpus $GPUS}
}
