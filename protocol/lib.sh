#!/usr/bin/env bash
# Shared settings of the protocol scripts (sourced, not run).  Every setting can be overridden from the environment:
#   NFES="4 5 6 8 10 15 20"   NFE budgets
#   SEEDSETS="0 1 2"          seed set k = seeds k*NSAMP .. (k+1)*NSAMP-1 (the same noise for every method);
#                             SEEDSETS_LARGE="0" for ImageNet-64 and SiT
#   NSAMP=50000 BATCH=250     samples per seed set, batch per GPU
#   METRICS=inception,dinov2  feature detectors (FID, IS, precision/recall need inception; FD_DINOv2 needs dinov2)
#   GPUS=0,1,2,3              GPUs of the job queue (default: all visible)
#   DATA=data                 CIFAR-10 directory (downloaded by torchvision)
#   IMAGENET=/path/train      ImageNet training images in class folders (ImageNet-64 and SiT)
#   DRY=1                     write the job files without running them
#   QUICK=1                   pipeline check: NFE 5 and 10, one seed set of 10k samples, 2.5k selection samples
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# downloads of torch.hub (DINOv2) and Hugging Face (SD-VAE, DDPM) stay inside the project, not in a shared ~/.cache
export TORCH_HOME=${TORCH_HOME:-$ROOT/.cache/torch}
export HF_HOME=${HF_HOME:-$ROOT/.cache/huggingface}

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
NFES=${NFES:-"4 5 6 8 10 15 20"}
SEEDSETS=${SEEDSETS:-"0 1 2"}
SEEDSETS_LARGE=${SEEDSETS_LARGE:-"0"}    # ImageNet-64 and SiT (one 50k set; "0 1 2" for three)
SELSEEDS_LARGE=${SELSEEDS_LARGE:-1000000-1002499}   # held-out seeds on ImageNet (2.5k, as AREX on SiT)
NSAMP=${NSAMP:-50000}
BATCH=${BATCH:-250}
METRICS=${METRICS:-inception,dinov2}
SELSEEDS=${SELSEEDS:-1000000-1009999}    # held-out seeds for parameter selection (AREX rho, teleportation, CAS)
DATA=${DATA:-data}
IMAGENET=${IMAGENET:-}
RUNS=${RUNS:-runs/$TAG}                  # QUICK runs never mix with the full study
PROF=${PROF:-profiles/$TAG}              # AREX profiles and held-out selections of this study
NFE_LIST=$(echo $NFES | tr ' ' ',')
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
    if [ -z "$IMAGENET" ] || [ ! -d "$IMAGENET" ]; then
        echo "set IMAGENET=/path/to/imagenet/train (class folders)" >&2
        [ "${DRY:-0}" = 1 ] || exit 1
    fi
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
