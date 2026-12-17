#!/usr/bin/env bash
# Follow-up after 20_imagenet64.sh and 30_sit256.sh (about 15-20 h on one RTX 4090).
# (A) ImageNet-64 at 5 NFE: every R > 0 of GC-R raises FID on held-out seeds.  Does GC help if it acts only on the
#     early steps?  The rank and the time restriction gc_s_min (GC only on steps ending at sigma >= s_min) are
#     selected jointly on the held-out seeds of the rank selection (scripts/seed_gcsmin.py reuses its candidates, so
#     only GC with s_min in SMINS is evaluated), for every LARGE_SOLVER at NFES_LARGE.  A 50k run follows where the
#     selection picks GC with s_min > 0 (otherwise it is the GC-R run of 20_imagenet64.sh).
# (B) SiT-XL/2: GC-R helps UniPC through the variant B(h) = h (bh1), while base UniPC selects bh2.  50k runs of base
#     UniPC bh1 without guidance and with CFG 1.5 separate the variant from GC.
#   DRY=1 bash protocol/45_followup.sh     (lists the jobs)
#   bash protocol/45_followup.sh
source "$(dirname "$0")/lib.sh"
NFES=$NFES_LARGE
SEEDSETS=$SEEDSETS_LARGE
SMINS=${SMINS:-"0.1,1,5"}
SM_RANKS=${SM_RANKS:-"0.01,0.03,0.1,0.3,0"}
LARGE_NFE_LIST=$(echo $NFES_LARGE | tr ' ' ',')

REF=refs/img64.pt
ST="--stats stats/img64.pt"
MODEL="--model edm2-img64-s"
P=$PROF/img64_s
R=$RUNS/img64/s
RSEL="python scripts/select_rho.py --nfes $LARGE_NFE_LIST --sel-seeds $SELSEEDS_LARGE --ref $REF $ST"
need $REF stats/img64.pt refs/in256.pt stats/in256_latents.pt
for s in $LARGE_SOLVERS; do need ${P}_gcrank_$s.json; done

# (A) selection
for s in $LARGE_SOLVERS; do
    now python scripts/seed_gcsmin.py ${P}_gcrank_$s.json ${P}_gcsmin_$s.json --smins $SMINS
done
jobs_begin gc_smin_sel
for s in $LARGE_SOLVERS; do
    if [ $s = unipc ]; then
        raw "$RSEL $MODEL --solver $s --gc --param variant,gc_rank,gc_s_min --values '1,2;$SM_RANKS;$SMINS'" \
            "--extend --out ${P}_gcsmin_$s.json"
    else
        raw "$RSEL $MODEL --solver $s --gc --param gc_rank,gc_s_min --values '$SM_RANKS;$SMINS'" \
            "--extend --out ${P}_gcsmin_$s.json"
    fi
done
jobs_run || exit 1
if [ "${DRY:-0}" != 1 ]; then
    for s in $LARGE_SOLVERS; do
        echo "$s: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" ${P}_gcsmin_$s.json)"
    done | tee results/gc_smin_selected_$TAG.txt
fi

# 50k runs
jobs_begin followup
for n in $NFES; do
    for s in $LARGE_SOLVERS; do
        if [ "${DRY:-0}" = 1 ] || python scripts/seed_gcsmin.py ${P}_gcsmin_$s.json --needs-run $n; then
            job $REF $R/${s}+gc-smin-sel_nfe$n $MODEL $ST --solver $s --nfe $n --gc --select-from ${P}_gcsmin_$s.json
        fi
    done
done
# (B)
for n in $NFES; do
    job refs/in256.pt $RUNS/sit256/nog/unipc-bh1_nfe$n --model sit-xl2-256 --stats stats/in256_latents.pt \
        --solver unipc --variant bh1 --nfe $n
    job refs/in256.pt $RUNS/sit256/cfg1.5/unipc-bh1_nfe$n --model sit-xl2-256 --stats stats/in256_latents.pt \
        --cfg 1.5 --center cfg --solver unipc --variant bh1 --nfe $n
done
jobs_run || exit 1
collect img64 $RUNS/img64
collect sit256 $RUNS/sit256
