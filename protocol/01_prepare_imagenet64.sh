#!/usr/bin/env bash
# ImageNet-64 (EDM2-S) preparation for protocol/20_imagenet64.sh.  Needs IMAGENET=/path/to/imagenet/train or
# IMAGENET_SRC=parquet:<glob>@1281167 (lib.sh).
#   Gaussian model (1.28M images and flips, d = 12288, class means and within-class covariance), references,
#   Gaussian-optimised time steps; GPU queue: aDDIM calibration, AREX profiles and rho (AB2, AB3), held-out selection
#   of the GC rank (GC-R) and UniPC variant, the teleportation level, the aDDIM / CAS options and grid, mean-guidance,
#   PAG and autoguidance weights (2.5k held-out samples).  Budgets: NFES_LARGE (default 5 and 10).
source "$(dirname "$0")/lib.sh"
NFES=$NFES_LARGE
NFE_LIST=$(echo $NFES | tr ' ' ',')
need_imagenet
need ckpt/inception-2015-12-05.pt refs/img64.pkl ckpt/edm2-img64-s-1073741-0.075.pkl

[ -f stats/img64.pt ] || now python scripts/fit_gaussian.py --data $IMAGENET_SRC --resolution 64 --flip \
    --out stats/img64.pt
[ -f refs/img64.pt ] || now python scripts/make_ref_stats.py --from-edm2-pkl refs/img64.pkl --data $IMAGENET_SRC \
    --resolution 64 --pool-images 50000 --out refs/img64.pt
now python scripts/optimize_schedule.py --stats stats/img64.pt --solver dpmpp2m --nfes $NFE_LIST --s-max 80 \
    --s-min 0.002 --prior ve --out schedules/img64_dpmpp2m

REF=refs/img64.pt
ST="--stats stats/img64.pt"
GG="--gg 0.1 --gg-interval 0.1,0.7"
SEL="python scripts/select_rho.py --nfes $NFE_LIST --sel-seeds $SELSEEDS_LARGE --ref $REF $ST"
RSEL=$SEL
MODEL="--model edm2-img64-s"
P=$PROF/img64_s
jobs_begin prep_img64
# GC rank and UniPC variant first: GC-R is the main method
raw "[ -f ${P}_unipc.json ] || $SEL $MODEL --solver unipc --param variant --values 1,2 --out ${P}_unipc.json"
gc_rank_jobs "$MODEL" $P "$LARGE_SOLVERS"
raw "( [ -f $P.pt ] || python scripts/measure_profile.py $MODEL $ST --out $P.pt )" \
    "&& ( [ -f ${P}_rho_ab2.json ] || $SEL $MODEL --solver arex --arex-scheme ab2 --profile $P.pt" \
    "--out ${P}_rho_ab2.json )" \
    "&& ( [ -f ${P}_rho_ab3.json ] || $SEL $MODEL --solver arex --arex-scheme ab3 --profile $P.pt" \
    "--out ${P}_rho_ab3.json )"
raw "( [ -f ${P}_gg.pt ] || python scripts/measure_profile.py $MODEL $ST $GG --out ${P}_gg.pt )" \
    "&& ( [ -f ${P}_gg_rho_ab2.json ] || $SEL $MODEL $GG --solver arex --arex-scheme ab2 --profile ${P}_gg.pt" \
    "--out ${P}_gg_rho_ab2.json )"
# aDDIM and CAS: their grid is selected as well on this VE model (cli.GRID_CHOICES; see 00_prepare_cifar10.sh)
raw "( [ -f stats/addim_img64_s.json ] || python scripts/calibrate_addim.py $MODEL --data $IMAGENET_SRC" \
    "--resolution 64 --out stats/addim_img64_s.json ) && ( [ -f ${P}_addim.json ] || $SEL $MODEL --solver addim" \
    "--addim-xvar stats/addim_img64_s.json --param final_mean,grid_choice --values '0,1;0,1,2' --out ${P}_addim.json )"
raw "[ -f ${P}_cas.json ] || $SEL $MODEL --solver cas --param cas_first_var,final_mean,grid_choice" \
    "--values '0,0.1;0,1;0,1,2' --out ${P}_cas.json"
raw "[ -f ${P}_tele.json ] || $SEL $MODEL --solver dpmpp2m --param teleport --values 2,5,10,20,40 --out ${P}_tele.json"
# baselines with a weight: selected separately without and with GC, so each is tuned for itself
for g in "" _gc; do
    G=${g:+--gc}
    raw "[ -f ${P}_mg$g.json ] || $SEL $MODEL --solver dpmpp2m $G --mg-interval 0.1,0.7 --param mg" \
        "--values 0.05,0.1,0.2,0.4 --out ${P}_mg$g.json"
    raw "[ -f ${P}_pag$g.json ] || $SEL $MODEL --solver dpmpp2m $G --param pag --values 0.25,0.5,1,2,3" \
        "--out ${P}_pag$g.json"
    # autoguidance: EDM2's scale 1.7 was tuned for 32 Heun steps (63 NFE); at few NFE it is also selected
    raw "[ -f ${P}_autog$g.json ] || $SEL --model edm2-img64-s-autog --gnet edm2-img64-xs-autog --solver dpmpp2m $G" \
        "--param autog --values 1.3,1.5,1.7,2.0,2.5 --out ${P}_autog$g.json"
done
jobs_run
