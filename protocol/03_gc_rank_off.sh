#!/usr/bin/env bash
# The no-GC candidate (R = 0) of the GC-R rank selection, for selections made before it existed (CIFAR-10 by
# 00_prepare_cifar10.sh, ImageNet-64 by 01_prepare_imagenet64.sh): gc_rank_jobs (lib.sh) evaluates only the missing
# candidate on the same held-out seeds and selects again.  Runs whose selection changed are moved to runs_stale/
# (scripts/stale_rsel.py) and sampled again by 10_cifar10.sh and 20_imagenet64.sh (sample.py --skip-existing, so the
# other runs are left as they are).  02_prepare_sit256.sh runs this first; SiT selections include R = 0 from the start.
source "$(dirname "$0")/lib.sh"
CIFAR_NFE_LIST=$NFE_LIST
LARGE_NFE_LIST=$(echo $NFES_LARGE | tr ' ' ',')
jobs_begin gc_rank_off
RSEL="python scripts/select_rho.py --nfes $CIFAR_NFE_LIST --sel-seeds ${RSELSEEDS:-1000000-1002499}"
RSEL="$RSEL --ref refs/cifar10.pt --stats stats/cifar10.pt"
GC_SOLVERS="ddim dpmpp2m dpmpp3m unipc deis ipndm"
gc_rank_jobs "--model edm-cifar10-uncond-vp" $PROF/cifar10_uvp "$GC_SOLVERS"
gc_rank_jobs "--model edm-cifar10-cond-vp" $PROF/cifar10_cvp "$GC_SOLVERS"
gc_rank_jobs "--model cfm-cifar10-otcfm" $PROF/cifar10_otcfm "$GC_SOLVERS"
[ "${SKIP_ICFM:-0}" = 1 ] || gc_rank_jobs "--model cfm-cifar10-icfm" $PROF/cifar10_icfm "$GC_SOLVERS"
if [ -f stats/img64.pt ]; then
    RSEL="python scripts/select_rho.py --nfes $LARGE_NFE_LIST --sel-seeds $SELSEEDS_LARGE --ref refs/img64.pt"
    RSEL="$RSEL --stats stats/img64.pt"
    gc_rank_jobs "--model edm2-img64-s" $PROF/img64_s "$LARGE_SOLVERS"
fi
jobs_run || exit 1
if [ "${DRY:-0}" = 1 ]; then exit 0; fi
for f in $PROF/cifar10_*_gcrank_*.json $PROF/img64_s_gcrank_*.json; do
    if [ -f "$f" ]; then
        echo "$f: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" "$f")"
    fi
done | tee results/gc_rank_off_selected_$TAG.txt
python scripts/stale_rsel.py $RUNS --stale-root runs_stale/$TAG || exit 1
bash "$(dirname "$0")/10_cifar10.sh" || exit 1
if [ -f stats/img64.pt ]; then
    bash "$(dirname "$0")/20_imagenet64.sh" || exit 1
fi
