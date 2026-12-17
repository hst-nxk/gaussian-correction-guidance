#!/usr/bin/env bash
# SADrift (Li et al., NeurIPS 2026) on SiT-XL/2 in our pipeline: the authors' released sampler (third_party/SADrift,
# gcgg/sadrift.py) with our seeds, labels, bf16 network, SD-VAE (mse) and FID, like every other SiT method.
# SADrift is Heun on a uniform grid: NFE = 2 (nodes - 1), even budgets only (the 5-NFE column uses 4 NFE and 6 NFE).
# Its strength (authors' default 0.75; 0 = their raw Heun) is selected on the held-out seeds of the other SiT
# baselines, with CFG 1.5 and without guidance.  Checks against the authors' release (5 nodes = 8 NFE, CFG 1.5,
# fp32 network, sd-vae-ft-ema: their FID 8.30 with the ADM evaluator; Heun 14.64 in their paper): the default strength
# in our setting and in theirs, and strength 0 in theirs.  About 8 h on one RTX 4090.
#   bash setup_third_party.sh            (clones SADrift @ 7cbda5e)
#   DRY=1 bash protocol/47_sadrift.sh ;  bash protocol/47_sadrift.sh
source "$(dirname "$0")/lib.sh"
SEEDSETS=$SEEDSETS_LARGE
SD_NFES=${SD_NFES:-"4 6 8 10"}
SD_NFES_NOG=${SD_NFES_NOG:-"4 10"}
STRENGTHS=${STRENGTHS:-"0,0.25,0.5,0.75,0.9"}
REF=refs/in256.pt
MODEL="--model sit-xl2-256"
CFG="--cfg 1.5"
P=$PROF/sit
R=$RUNS/sit256
need $REF third_party/SADrift/src/sadrift/sit.py
now python -m pytest -q tests/test_sadrift.py

jobs_begin sadrift_sel
SEL="python scripts/select_rho.py --sel-seeds $SELSEEDS_LARGE --ref $REF $MODEL --solver sadrift"
[ -f ${P}_cfg1.5_sadrift.json ] || raw "$SEL $CFG --nfes $(echo $SD_NFES | tr ' ' ',') --param sadrift_strength" \
    "--values=$STRENGTHS --out ${P}_cfg1.5_sadrift.json"
[ -f ${P}_sadrift.json ] || raw "$SEL --nfes $(echo $SD_NFES_NOG | tr ' ' ',') --param sadrift_strength" \
    "--values=$STRENGTHS --out ${P}_sadrift.json"
jobs_run || exit 1
if [ "${DRY:-0}" != 1 ]; then
    for f in ${P}_cfg1.5_sadrift.json ${P}_sadrift.json; do
        echo "$f: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" $f)"
    done | tee results/sadrift_selected_$TAG.txt
fi

jobs_begin sadrift
for n in $SD_NFES; do
    job $REF $R/cfg1.5/sadrift_nfe$n $MODEL $CFG --solver sadrift --nfe $n --select-from ${P}_cfg1.5_sadrift.json
done
for n in $SD_NFES_NOG; do
    job $REF $R/nog/sadrift_nfe$n $MODEL --solver sadrift --nfe $n --select-from ${P}_sadrift.json
done
# checks against the release (5 nodes = 8 NFE)
job $REF $R/cfg1.5/sadrift-default_nfe8 $MODEL $CFG --solver sadrift --nfe 8 --sadrift-strength 0.75
job $REF $R/repro/sadrift-fp32-ema_nfe8 $MODEL $CFG --solver sadrift --nfe 8 --sadrift-strength 0.75 \
    --precision fp32 --vae ema
job $REF $R/repro/sadrift-heun-fp32-ema_nfe8 $MODEL $CFG --solver sadrift --nfe 8 --sadrift-strength 0 \
    --precision fp32 --vae ema
jobs_run || exit 1
collect sit256 $R
