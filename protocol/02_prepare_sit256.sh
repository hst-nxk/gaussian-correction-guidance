#!/usr/bin/env bash
# SiT-XL/2 (latent ImageNet-256) preparation for protocol/30_sit256.sh.  Needs IMAGENET=/path/to/imagenet/train or
# IMAGENET_SRC=parquet:<glob>@1281167 (lib.sh).  Budgets NFES_LARGE (default 5 and 10).
#   Gaussian model of the SD-VAE latents (d = 4096; class means and within-class covariance), references (ADM
#   reference batch; DINOv2 statistics of 200k training images), Gaussian-optimised time steps; GPU queue: aDDIM
#   calibration, AREX profiles and rho (plain field; CFG 1.5 with AREX-C), held-out selections of the teleportation
#   level, CAS first-step variance, mean-guidance and PAG weights and the CFG-with-interval scale (2.5k samples).
# FIT_IMAGES=300000 fits the latent Gaussian on a random subset (default: all images).
# Self-sample moments at CFG 1.5 (the canonical AREX-C setting on SiT in the revised AREX paper): SELF_PER_CLASS
# samples per class (default 25, as AREX; 5 with QUICK) with DPM-Solver++(3M) at 50 NFE, their Gaussian fit, and
# AREX-C's alpha, profile and rho on it.
source "$(dirname "$0")/lib.sh"
# first the no-GC candidate of GC-R for the CIFAR-10 and ImageNet-64 selections made before it existed
if [ "${SKIP_GC_OFF:-0}" != 1 ] && [ "${DRY:-0}" != 1 ]; then
    bash "$(dirname "$0")/03_gc_rank_off.sh" || exit 1
fi
NFES=$NFES_LARGE
NFE_LIST=$(echo $NFES | tr ' ' ',')
need_imagenet
need ckpt/inception-2015-12-05.pt ckpt/SiT-XL-2-256.pt refs/VIRTUAL_imagenet256_labeled.npz

[ -f stats/in256_latents.pt ] || now python scripts/fit_gaussian.py --data $IMAGENET_SRC --resolution 256 --flip \
    --encode-vae mse ${FIT_IMAGES:+--max-images $FIT_IMAGES} --out stats/in256_latents.pt
[ -f refs/in256.pt ] || now python scripts/make_ref_stats.py --from-adm-npz refs/VIRTUAL_imagenet256_labeled.npz \
    --data $IMAGENET_SRC --resolution 256 --metrics dinov2 --max-images 200000 --out refs/in256.pt
now python scripts/optimize_schedule.py --stats stats/in256_latents.pt --solver dpmpp2m --nfes $NFE_LIST --s-max 999 \
    --s-min 0.001 --prior fm --out schedules/in256_dpmpp2m

REF=refs/in256.pt
ST="--stats stats/in256_latents.pt"
GG="--gg 0.1 --gg-interval 0.1,0.7"
CFG="--cfg 1.5 --center cfg"
SEL="python scripts/select_rho.py --nfes $NFE_LIST --sel-seeds $SELSEEDS_LARGE --ref $REF $ST"
MODEL="--model sit-xl2-256"
P=$PROF/sit
if [ "${QUICK:-0}" = 1 ]; then SELF_PER_CLASS=${SELF_PER_CLASS:-5}; fi
SELF_PER_CLASS=${SELF_PER_CLASS:-25}
SELF_LAT=stats/sit_self_cfg1.5_latents_$TAG.pt
SELF=stats/in256_self_cfg1.5_$TAG.pt
CFGS="--cfg 1.5 --center class"   # self-sample class means are already the guided ones
STS="--stats $SELF"
RSEL=$SEL
SELS="python scripts/select_rho.py --nfes $NFE_LIST --sel-seeds $SELSEEDS_LARGE --ref $REF $STS"
jobs_begin prep_sit
# GC rank (GC-R) and UniPC variant first, without guidance and with CFG 1.5 (GC centred at mu_c + w (mu_c - mu))
raw "[ -f ${P}_unipc.json ] || $SEL $MODEL --solver unipc --param variant --values 1,2 --out ${P}_unipc.json"
gc_rank_jobs "$MODEL" $P "$LARGE_SOLVERS"
gc_rank_jobs "$MODEL $CFG" ${P}_cfg1.5 "$LARGE_SOLVERS"
# self-sample moments of the CFG 1.5 model, then AREX-C on them
raw "( [ -f $SELF_LAT ] || python scripts/self_sample.py $MODEL $ST $CFG --solver dpmpp3m --nfe 50" \
    "--per-class $SELF_PER_CLASS --out $SELF_LAT )" \
    "&& ( [ -f $SELF ] || python scripts/fit_gaussian.py --latents $SELF_LAT --no-dct --out $SELF )" \
    "&& ( [ -f ${P}_self_cfg1.5.pt ] || python scripts/measure_profile.py $MODEL $STS $CFGS --arex-center alpha" \
    "--fit-alpha --out ${P}_self_cfg1.5.pt )" \
    "&& ( [ -f ${P}_self_cfg1.5_rho_ab2.json ] || $SELS $MODEL $CFGS --solver arex --arex-scheme ab2" \
    "--arex-center alpha --profile ${P}_self_cfg1.5.pt --out ${P}_self_cfg1.5_rho_ab2.json )"
raw "( [ -f stats/addim_sit.json ] || python scripts/calibrate_addim.py $MODEL --data $IMAGENET_SRC --resolution 256" \
    "--latents --out stats/addim_sit.json ) && ( [ -f ${P}_addim.json ] || $SEL $MODEL --solver addim" \
    "--addim-xvar stats/addim_sit.json --param final_mean --values 0,1 --out ${P}_addim.json )"
raw "( [ -f $P.pt ] || python scripts/measure_profile.py $MODEL $ST --out $P.pt )" \
    "&& ( [ -f ${P}_rho_ab2.json ] || $SEL $MODEL --solver arex --arex-scheme ab2 --profile $P.pt" \
    "--out ${P}_rho_ab2.json )"
raw "( [ -f ${P}_cfg1.5.pt ] || python scripts/measure_profile.py $MODEL $ST $CFG --arex-center alpha --fit-alpha" \
    "--out ${P}_cfg1.5.pt )" \
    "&& ( [ -f ${P}_cfg1.5_rho_ab2.json ] || $SEL $MODEL $CFG --solver arex --arex-scheme ab2 --arex-center alpha" \
    "--profile ${P}_cfg1.5.pt --out ${P}_cfg1.5_rho_ab2.json )"
raw "( [ -f ${P}_gg.pt ] || python scripts/measure_profile.py $MODEL $ST $GG --out ${P}_gg.pt )" \
    "&& ( [ -f ${P}_gg_rho_ab2.json ] || $SEL $MODEL $GG --solver arex --arex-scheme ab2 --profile ${P}_gg.pt" \
    "--out ${P}_gg_rho_ab2.json )"
raw "[ -f ${P}_tele.json ] || $SEL $MODEL --solver dpmpp2m --param teleport --values 2,5,10,20,40 --out ${P}_tele.json"
raw "[ -f ${P}_cas.json ] || $SEL $MODEL --solver cas --param cas_first_var,final_mean" \
    "--values '0,0.1;0,1' --out ${P}_cas.json"
# baselines with a weight: selected separately without and with GC, so each is tuned for itself
for g in "" _gc; do
    G=${g:+--gc}
    raw "[ -f ${P}_mg$g.json ] || $SEL $MODEL --solver dpmpp2m $G --mg-interval 0.1,0.7 --param mg" \
        "--values 0.05,0.1,0.2,0.4 --out ${P}_mg$g.json"
    raw "[ -f ${P}_pag$g.json ] || $SEL $MODEL --solver dpmpp2m $G --param pag --values 0.25,0.5,1,2,3" \
        "--out ${P}_pag$g.json"
    # CFG with a guidance interval: weight and interval (published ones, cli.CFG_INTERVAL_PRESETS)
    raw "[ -f ${P}_cfgint$g.json ] || $SEL $MODEL --solver dpmpp2m $G --center cfg" \
        "--param cfg,cfg_interval_preset --values '1.5,2,2.5,3,4;1,2,3,4,5' --out ${P}_cfgint$g.json"
done
jobs_run
