#!/usr/bin/env bash
# CIFAR-10 main study (appendix "Experimental Protocol").  EDM uncond-VP and TorchCFM OT-CFM: seven solvers with and without GC, AREX,
# CAB, aDDIM, covariance-aware sampling, teleportation, Gaussian-optimised time steps, DPM-Solver-v3 (EDM only),
# GG alone / with GC / with AREX, and mean guidance.  EDM cond-VP: guidance with the class-conditional Gaussian.
# GC is reported in full (+gc) and with its held-out rank (+gc-rsel, GC on the leading eigen-directions).
# I-CFM (independent coupling): the solvers with and without GC, AREX, CAB.
# Run protocol/00_prepare_cifar10.sh first (same QUICK / NFES settings).
source "$(dirname "$0")/lib.sh"
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
GG="--gg 0.1 --gg-interval 0.1,0.7"
MGI="--mg-interval 0.1,0.7"
need $REF stats/cifar10.pt
jobs_begin cifar10

for M in uvp otcfm; do
    case $M in
        uvp)   MODEL="--model edm-cifar10-uncond-vp"; CAB="--grid cab_edm"; OPT=schedules/cifar10_edm_dpmpp2m ;;
        otcfm) MODEL="--model cfm-cifar10-otcfm";     CAB="";               OPT=schedules/cifar10_fm_dpmpp2m ;;
    esac
    P=$PROF/cifar10_$M
    R=$RUNS/cifar10/$M
    need ${P}_unipc.json ${P}_addim.json
    need $P.pt ${P}_rho_ab2.json ${P}_rho_ab3.json ${P}_rho_ab2_nophi.json ${P}_gg.pt ${P}_gg_rho_ab2.json ${P}_tele.json ${P}_cas.json \
         ${P}_mg.json ${P}_mg_gc.json stats/addim_cifar10_$M.json
    for n in $NFES; do
        for s in ddim dpmpp2m dpmpp3m unipc deis ipndm heun; do
            X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
            job $REF $R/${s}_nfe$n    $MODEL $ST --solver $s --nfe $n $X
            job $REF $R/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $X
            [ $s = heun ] || job $REF $R/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc \
                --select-from ${P}_gcrank_$s.json
        done
        for sc in ab2 ab3; do
            job $REF $R/arex-${sc}_nfe$n $MODEL $ST --solver arex --arex-scheme $sc --nfe $n --profile $P.pt \
                --arex-rho-from ${P}_rho_$sc.json
        done
        job $REF $R/arex-ab2-nophi_nfe$n $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
            --arex-no-phi --arex-rho-from ${P}_rho_ab2_nophi.json
        job $REF $R/cab_nfe$n   $MODEL $ST --solver cab --nfe $n $CAB
        job $REF $R/addim_nfe$n $MODEL $ST --solver addim --nfe $n --addim-xvar stats/addim_cifar10_$M.json \
            --select-from ${P}_addim.json
        job $REF $R/cas_nfe$n   $MODEL $ST --solver cas --nfe $n --select-from ${P}_cas.json
        job $REF $R/tele+dpmpp2m_nfe$n    $MODEL $ST --solver dpmpp2m --nfe $n --select-from ${P}_tele.json
        job $REF $R/tele+dpmpp2m+gc_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_tele.json
        job $REF $R/opt+dpmpp2m_nfe$n     $MODEL $ST --solver dpmpp2m --nfe $n --grid list:${OPT}_nfe$n.json
        job $REF $R/opt+dpmpp2m+gc_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n --gc --grid list:${OPT}_nfe$n.json
        job $REF $R/dpmpp2m+gg_nfe$n      $MODEL $ST --solver dpmpp2m --nfe $n $GG
        job $REF $R/dpmpp2m+gc+gg_nfe$n   $MODEL $ST --solver dpmpp2m --nfe $n --gc $GG
        job $REF $R/unipc+gc+gg_nfe$n     $MODEL $ST --solver unipc --nfe $n --gc $GG --select-from ${P}_unipc.json
        job $REF $R/arex-ab2+gg_nfe$n     $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n $GG \
            --profile ${P}_gg.pt --arex-rho-from ${P}_gg_rho_ab2.json
        job $REF $R/dpmpp2m+gc+mg_nfe$n   $MODEL $ST --solver dpmpp2m --nfe $n --gc $MGI --select-from ${P}_mg_gc.json
    done
done

# class-conditional EDM: GG with the class-conditional Gaussian (class means, within-class covariance)
M=cvp
MODEL="--model edm-cifar10-cond-vp"
P=$PROF/cifar10_$M
R=$RUNS/cifar10/$M
need $P.pt ${P}_rho_ab2.json ${P}_gg.pt ${P}_gg_rho_ab2.json ${P}_mg.json ${P}_mg_gc.json ${P}_unipc.json
for n in $NFES; do
    for s in dpmpp2m unipc deis ipndm heun; do
        X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
        job $REF $R/${s}_nfe$n    $MODEL $ST --solver $s --nfe $n $X
        job $REF $R/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $X
        [ $s = heun ] || job $REF $R/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc \
            --select-from ${P}_gcrank_$s.json
    done
    job $REF $R/arex-ab2_nfe$n      $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
        --arex-rho-from ${P}_rho_ab2.json
    job $REF $R/dpmpp2m+gg_nfe$n    $MODEL $ST --solver dpmpp2m --nfe $n $GG
    job $REF $R/dpmpp2m+gc+gg_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc $GG
    job $REF $R/arex-ab2+gg_nfe$n   $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n $GG --profile ${P}_gg.pt \
        --arex-rho-from ${P}_gg_rho_ab2.json
    job $REF $R/dpmpp2m+mg_nfe$n    $MODEL $ST --solver dpmpp2m --nfe $n $MGI --select-from ${P}_mg.json
    job $REF $R/dpmpp2m+gc+mg_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc $MGI --select-from ${P}_mg_gc.json
done

# I-CFM (independent coupling): the flow model whose velocity is the probability-flow ODE of GC's Gaussian flow
if [ "${SKIP_ICFM:-0}" != 1 ]; then
    [ "${DRY:-0}" = 1 ] || need ckpt/cfm_cifar10_weights_step_400000.pt
    M=icfm
    MODEL="--model cfm-cifar10-icfm"
    P=$PROF/cifar10_$M
    R=$RUNS/cifar10/$M
    need $P.pt ${P}_main_rho_ab2.json ${P}_main_rho_ab3.json ${P}_unipc.json
    for n in $NFES; do
        for s in ddim dpmpp2m dpmpp3m unipc deis ipndm; do
            X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
            job $REF $R/${s}_nfe$n         $MODEL $ST --solver $s --nfe $n $X
            job $REF $R/${s}+gc_nfe$n      $MODEL $ST --solver $s --nfe $n --gc $X
            job $REF $R/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc --select-from ${P}_gcrank_$s.json
        done
        for sc in ab2 ab3; do
            job $REF $R/arex-${sc}_nfe$n $MODEL $ST --solver arex --arex-scheme $sc --nfe $n --profile $P.pt \
                --arex-rho-from ${P}_main_rho_$sc.json
        done
        job $REF $R/cab_nfe$n $MODEL $ST --solver cab --nfe $n
    done
fi

# DPM-Solver-v3 with its empirical model statistics (official code; EDM uncond-VP only)
if [ -d third_party/DPM-Solver-v3/codebases/edm/statistics/edm-cifar10-32x32-uncond-vp ]; then
    for n in $NFES; do
        for k in $SEEDSETS; do
            d=$RUNS/cifar10/uvp/dpmv3_nfe$n/s$k
            raw "python scripts/run_dpmv3.py --nfe $n --seeds $(seed_range $k) --batch $BATCH --metrics $METRICS" \
                "--timing --skip-existing --out $d && python scripts/evaluate.py --runs $d --ref $REF"
        done
    done
else
    echo "DPM-Solver-v3 EMS not found: DPM-Solver-v3 is skipped (see setup_third_party.sh)" >&2
fi

jobs_run
collect cifar10 $RUNS/cifar10
