#!/usr/bin/env bash
# CIFAR-10 preparation for protocol/10_cifar10.sh and 50_ablations.sh (run once per study; QUICK=1 for the check).
#   CPU: Gaussian models, reference statistics, Gaussian-optimised time steps.
#   GPU job queue: aDDIM calibration, AREX residual profiles and rho, held-out selection of the teleportation
#   level, the CAS first-step variance, the mean-guidance weight and the GC rank (--gc-rank: GC on the leading
#   eigen-directions only; see protocol/17_gc_rank.sh).  I-CFM (independent coupling) is prepared as the main flow
#   model next to OT-CFM: its velocity is the probability-flow ODE that the Gaussian flow of GC assumes.
source "$(dirname "$0")/lib.sh"
need ckpt/inception-2015-12-05.pt refs/cifar10-32x32.npz ckpt/edm-cifar10-32x32-uncond-vp.pkl \
     ckpt/edm-cifar10-32x32-cond-vp.pkl ckpt/otcfm_cifar10_weights_step_400000.pt

# Gaussian models: the 50k training images and their flips (float64); smaller fits for the ablation
[ -f stats/cifar10.pt ] || now python scripts/fit_gaussian.py --data cifar10:$DATA --flip --out stats/cifar10.pt
for n in 500 2000 10000; do
    [ -f stats/cifar10_n$n.pt ] || now python scripts/fit_gaussian.py --data cifar10:$DATA --flip --max-images $n \
        --seed 1 --out stats/cifar10_n$n.pt
done
# references: EDM's Inception statistics of the training set; DINOv2 statistics and the P/R pool from the data
[ -f refs/cifar10.pt ] || now python scripts/make_ref_stats.py --from-edm-npz refs/cifar10-32x32.npz \
    --data cifar10:$DATA --metrics dinov2 --pool-images 50000 --out refs/cifar10.pt
# Gaussian-optimised time steps (Hurault et al.) for DPM-Solver++(2M): EDM models (VE, 80 -> 0.002), TorchCFM (fm)
now python scripts/optimize_schedule.py --stats stats/cifar10.pt --solver dpmpp2m --nfes $NFE_LIST --s-max 80 \
    --s-min 0.002 --prior ve --out schedules/cifar10_edm_dpmpp2m
now python scripts/optimize_schedule.py --stats stats/cifar10.pt --solver dpmpp2m --nfes $NFE_LIST --s-max 999 \
    --s-min 0.001 --prior fm --out schedules/cifar10_fm_dpmpp2m

REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
GG="--gg 0.1 --gg-interval 0.1,0.7"
SEL="python scripts/select_rho.py --nfes $NFE_LIST --sel-seeds $SELSEEDS --ref $REF $ST"
# the selections that protocol/40_extend.sh also uses at 15 and 20 NFE cover SEL_NFES
SELX="python scripts/select_rho.py --nfes $SEL_NFE_LIST --sel-seeds $SELSEEDS --ref $REF $ST"
# GC rank (lib.sh gc_rank_jobs): 2.5k held-out samples per candidate (as AREX on SiT); 0 = all directions (full GC)
RSEL="python scripts/select_rho.py --nfes $NFE_LIST --sel-seeds ${RSELSEEDS:-1000000-1002499} --ref $REF $ST"
GC_SOLVERS="ddim dpmpp2m dpmpp3m unipc deis ipndm"
jobs_begin prep_cifar10
for M in uvp cvp otcfm; do
    case $M in
        uvp)   MODEL="--model edm-cifar10-uncond-vp" ;;
        cvp)   MODEL="--model edm-cifar10-cond-vp" ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm" ;;
    esac
    P=$PROF/cifar10_$M
    # AREX: residual profile of the field, then rho per NFE (AB2; AB3 for the unconditional models); the same
    # for the GG-guided field (AB2)
    AB3=""
    if [ $M != cvp ]; then
        AB3="&& ( [ -f ${P}_rho_ab3.json ] || $SEL $MODEL --solver arex --arex-scheme ab3 --profile $P.pt --out ${P}_rho_ab3.json )"
        # AREX-AB2 without the residual profile (its rho selected the same way): separates the exact Gaussian part
        # from the profile, which carries much of AREX's gain (AREX rebuttal, Table 14: 23.67 -> 12.20 at 4 NFE)
        AB3="$AB3 && ( [ -f ${P}_rho_ab2_nophi.json ] || $SEL $MODEL --solver arex --arex-scheme ab2 --profile $P.pt --arex-no-phi --out ${P}_rho_ab2_nophi.json )"
    fi
    raw "( [ -f $P.pt ] || python scripts/measure_profile.py $MODEL $ST --out $P.pt )" \
        "&& ( [ -f ${P}_rho_ab2.json ] || $SELX $MODEL --solver arex --arex-scheme ab2 --profile $P.pt" \
        "--out ${P}_rho_ab2.json )" $AB3
    raw "( [ -f ${P}_gg.pt ] || python scripts/measure_profile.py $MODEL $ST $GG --out ${P}_gg.pt )" \
        "&& ( [ -f ${P}_gg_rho_ab2.json ] || $SEL $MODEL $GG --solver arex --arex-scheme ab2 --profile ${P}_gg.pt" \
        "--out ${P}_gg_rho_ab2.json )"
    # mean-guidance weight on the held-out seeds
    # baselines with a weight: selected separately without and with GC, so each is tuned for itself
    for g in "" _gc; do
        G=${g:+--gc}
        raw "[ -f ${P}_mg$g.json ] || $SEL $MODEL --solver dpmpp2m $G --mg-interval 0.1,0.7 --param mg" \
            "--values 0.05,0.1,0.2,0.4 --out ${P}_mg$g.json"
    done
    # UniPC variant (B(h) = h or e^h - 1) per NFE: DPM-Solver-v3 reports the better of the two; here on held-out seeds
    raw "[ -f ${P}_unipc.json ] || $SELX $MODEL --solver unipc --param variant --values 1,2 --out ${P}_unipc.json"
    gc_rank_jobs "$MODEL" $P "$GC_SOLVERS"
    if [ $M = cvp ]; then
        continue
    fi
    # unconditional models: aDDIM x_var(s) calibrated on training images, then whether its last step is plain DDIM;
    # held-out selection of the teleportation level, and of the CAS first-step variance and last step.  aDDIM and CAS
    # inject a scalar posterior variance that inflates the low-variance directions and rely on a last step from a
    # large noise level to 0 to remove it (cli.GRID_CHOICES): on EDM their grid is selected as well (0 = EDM rho = 7
    # to s_min, 1 = logSNR, 2 = uniform flow time to 0); flow models keep their grid.
    ADDIM_P="final_mean"; ADDIM_V="0,1"; CAS_P="cas_first_var,final_mean"; CAS_V="0,0.1;0,1"
    if [ $M = uvp ]; then
        ADDIM_P="$ADDIM_P,grid_choice"; ADDIM_V="$ADDIM_V;0,1,2"; CAS_P="$CAS_P,grid_choice"; CAS_V="$CAS_V;0,1,2"
    fi
    raw "( [ -f stats/addim_cifar10_$M.json ] || python scripts/calibrate_addim.py $MODEL --data cifar10:$DATA" \
        "--out stats/addim_cifar10_$M.json ) && ( [ -f ${P}_addim.json ] || $SEL $MODEL --solver addim" \
        "--addim-xvar stats/addim_cifar10_$M.json --param $ADDIM_P --values '$ADDIM_V' --out ${P}_addim.json )"
    raw "[ -f ${P}_tele.json ] || $SEL $MODEL --solver dpmpp2m --param teleport --values 2,5,10,20,40" \
        "--out ${P}_tele.json"
    raw "[ -f ${P}_cas.json ] || $SEL $MODEL --solver cas --param $CAS_P" \
        "--values '$CAS_V' --out ${P}_cas.json"
done
# I-CFM: AREX profile and rho at the study's NFEs (files apart from protocol/06's 4/8/16-NFE reproduction), UniPC
# variant, GC rank
if [ "${SKIP_ICFM:-0}" != 1 ]; then
    [ "${DRY:-0}" = 1 ] || need ckpt/cfm_cifar10_weights_step_400000.pt    # I-CFM is part of the study: stop if missing
    MODEL="--model cfm-cifar10-icfm"
    P=$PROF/cifar10_icfm
    raw "( [ -f $P.pt ] || python scripts/measure_profile.py $MODEL $ST --out $P.pt )" \
        "&& ( [ -f ${P}_main_rho_ab2.json ] || $SEL $MODEL --solver arex --arex-scheme ab2 --profile $P.pt --out ${P}_main_rho_ab2.json )" \
        "&& ( [ -f ${P}_main_rho_ab3.json ] || $SEL $MODEL --solver arex --arex-scheme ab3 --profile $P.pt --out ${P}_main_rho_ab3.json )"
    raw "[ -f ${P}_unipc.json ] || $SELX $MODEL --solver unipc --param variant --values 1,2 --out ${P}_unipc.json"
    gc_rank_jobs "$MODEL" $P "$GC_SOLVERS"
fi
jobs_run
