#!/usr/bin/env bash
# SADrift strength beyond the grid of 47: there the held-out selection picked the largest candidate (0.9) at every NFE,
# with and without guidance, and FID was still falling.  The released sampler accepts 0 <= strength < 1, so the grid
# gains 0.95 and 0.99.  The selections of 47 are copied (*_ext.json) and extended on the same held-out seeds; a 50k
# run follows only at the NFEs whose selected strength changes (the other NFEs keep the 47 run).  The 47 jsons and
# runs stay untouched.  About 30 min of selection, plus about 1 h per NFE that changes, on one RTX 4090.
#   run after 47:  DRY=1 bash protocol/48_sadrift_ext.sh ;  bash protocol/48_sadrift_ext.sh
source "$(dirname "$0")/lib.sh"
SEEDSETS=$SEEDSETS_LARGE
SD_NFES=${SD_NFES:-"4 6 8 10"}
SD_NFES_NOG=${SD_NFES_NOG:-"4 10"}
EXT_STRENGTHS=${EXT_STRENGTHS:-"0.95,0.99"}
REF=refs/in256.pt
MODEL="--model sit-xl2-256"
CFG="--cfg 1.5"
P=$PROF/sit
R=$RUNS/sit256
need $REF third_party/SADrift/src/sadrift/sit.py ${P}_cfg1.5_sadrift.json ${P}_sadrift.json

for g in cfg1.5_ ""; do
    [ -f ${P}_${g}sadrift_ext.json ] || now cp ${P}_${g}sadrift.json ${P}_${g}sadrift_ext.json
done

jobs_begin sadrift_ext_sel
SEL="python scripts/select_rho.py --sel-seeds $SELSEEDS_LARGE --ref $REF $MODEL --solver sadrift"
raw "$SEL $CFG --nfes $(echo $SD_NFES | tr ' ' ',') --param sadrift_strength --values=$EXT_STRENGTHS --extend" \
    "--out ${P}_cfg1.5_sadrift_ext.json"
raw "$SEL --nfes $(echo $SD_NFES_NOG | tr ' ' ',') --param sadrift_strength --values=$EXT_STRENGTHS --extend" \
    "--out ${P}_sadrift_ext.json"
jobs_run || exit 1

# changed OLD NEW NFES: the NFEs whose selected strength differs (every NFE with DRY=1, when NEW is not extended yet)
changed() {
    if [ "${DRY:-0}" = 1 ]; then echo $3; return 0; fi
    python -c "
import json, sys
old, new = (json.load(open(f))['best'] for f in sys.argv[1:3])
print(' '.join(n for n in sys.argv[3].split() if new[n] != old[n]))
" "$1" "$2" "$3"
}
CH_CFG=$(changed ${P}_cfg1.5_sadrift.json ${P}_cfg1.5_sadrift_ext.json "$SD_NFES")
CH_NOG=$(changed ${P}_sadrift.json ${P}_sadrift_ext.json "$SD_NFES_NOG")
if [ "${DRY:-0}" != 1 ]; then
    for f in ${P}_cfg1.5_sadrift_ext.json ${P}_sadrift_ext.json; do
        echo "$f: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" $f)"
    done | tee results/sadrift_ext_selected_$TAG.txt
    echo "new 50k runs: cfg1.5 NFE [$CH_CFG], no guidance NFE [$CH_NOG]" | tee -a results/sadrift_ext_selected_$TAG.txt
fi

jobs_begin sadrift_ext
for n in $CH_CFG; do
    job $REF $R/cfg1.5/sadrift-ext_nfe$n $MODEL $CFG --solver sadrift --nfe $n --select-from ${P}_cfg1.5_sadrift_ext.json
done
for n in $CH_NOG; do
    job $REF $R/nog/sadrift-ext_nfe$n $MODEL --solver sadrift --nfe $n --select-from ${P}_sadrift_ext.json
done
if [ -n "$CH_CFG$CH_NOG" ]; then
    jobs_run || exit 1
fi
collect sit256 $R
