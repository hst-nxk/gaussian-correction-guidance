#!/usr/bin/env bash
# Sampling latency and peak memory at small and large batches (reviewer question: is "no extra NFE" also negligible
# latency?), on ImageNet-64 (d = 12288, the largest eigenbasis) and SiT-XL/2 with CFG 1.5 (d = 4096), at 10 NFE.
# Base solver, full GC and GC-R (same selections as the main runs), and the baselines AREX, CAB and SADrift.
# scripts/latency.py times each configuration with CUDA synchronisation: end-to-end latency (sampling + decoding)
# and the split into network time and solver time (solver + GC).  No images, no metrics; one configuration after the
# other on one GPU.  The GPU is shared: run it when no other job uses the GPU; the summary marks rows measured on a
# busy GPU.
#   BATCHES="1,16,250"   batch sizes
#   LAT_PARTS="img64 sit" restricts the parts
#   DRY=1 bash protocol/59_latency.sh ;  bash protocol/59_latency.sh
source "$(dirname "$0")/lib.sh"
BATCHES=${BATCHES:-"1,16,250"}
LAT_PARTS=${LAT_PARTS:-"img64 sit"}
NFE=${LAT_NFE:-10}
OUT=results/latency_$TAG.jsonl
if [ "${DRY:-0}" != 1 ] && [ -s "$OUT" ]; then
    mv "$OUT" "$OUT.$(date +%Y%m%d_%H%M%S).bak"
fi

lat() {   # lat NAME OPTIONS...
    local name=$1
    shift
    local cmd="python scripts/latency.py --batches $BATCHES --out $OUT --name $name --nfe $NFE $*"
    echo "$cmd"
    if [ "${DRY:-0}" != 1 ]; then
        eval "$cmd" 2>&1 | tee -a "logs/latency_$TAG.log" || echo "latency run failed: $name" >&2
    fi
}

case " $LAT_PARTS " in *" img64 "*)
    MODEL="--model edm2-img64-s --stats stats/img64.pt"
    P=$PROF/img64_s
    need stats/img64.pt $P.pt ${P}_rho_ab2.json ${P}_unipc.json ${P}_gcrank_unipc.json
    lat img64/dpmpp2m          $MODEL --solver dpmpp2m
    lat img64/dpmpp2m+gc       $MODEL --solver dpmpp2m --gc
    lat img64/unipc            $MODEL --solver unipc --select-from ${P}_unipc.json
    lat img64/unipc+gc-rsel    $MODEL --solver unipc --gc --select-from ${P}_gcrank_unipc.json
    lat img64/arex-ab2         $MODEL --solver arex --arex-scheme ab2 --profile $P.pt --arex-rho-from ${P}_rho_ab2.json
    lat img64/cab              $MODEL --solver cab --grid cab_edm
;; esac

case " $LAT_PARTS " in *" sit "*)
    MODEL="--model sit-xl2-256 --stats stats/in256_latents.pt"
    CFG="--cfg 1.5 --center cfg"
    P=$PROF/sit
    need stats/in256_latents.pt ${P}_unipc.json ${P}_cfg1.5_gcrank_unipc.json ${P}_cfg1.5.pt \
         ${P}_cfg1.5_rho_ab2.json ${P}_cfg1.5_sadrift.json
    lat sit-cfg1.5/unipc         $MODEL $CFG --solver unipc --select-from ${P}_unipc.json
    lat sit-cfg1.5/unipc+gc-rsel $MODEL $CFG --solver unipc --gc --select-from ${P}_cfg1.5_gcrank_unipc.json
    lat sit-cfg1.5/dpmpp2m       $MODEL $CFG --solver dpmpp2m
    lat sit-cfg1.5/dpmpp2m+gc    $MODEL $CFG --solver dpmpp2m --gc
    lat sit-cfg1.5/arex-c-ab2    $MODEL $CFG --solver arex --arex-scheme ab2 --arex-center alpha \
        --profile ${P}_cfg1.5.pt --arex-rho-from ${P}_cfg1.5_rho_ab2.json
    lat sit-cfg1.5/sadrift       --model sit-xl2-256 --cfg 1.5 --solver sadrift --select-from ${P}_cfg1.5_sadrift.json
;; esac

if [ "${DRY:-0}" != 1 ]; then
    python scripts/latency.py --summarize "$OUT" | tee "results/latency_$TAG.md"
fi
