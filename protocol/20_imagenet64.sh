#!/usr/bin/env bash
# ImageNet-64 study with EDM2-S (Appendix H), GC with the class-conditional full-covariance Gaussian (d = 12288).
#   Unguided EDM2-S (FID preset, EMA 0.075): LARGE_SOLVERS (default DPM-Solver++(2M), UniPC, Heun) with and
#   without GC, and the baselines.
#   Guidance at equal NFE: GG (w = 0.1 on t in [0.1, 0.7]) alone / with GC / with AREX, mean guidance, PAG, and
#   autoguidance (EDM2's FID preset: S at EMA 0.045 guided by XS at EMA 0.110, scale 1.7, and the
#   scale selected on held-out seeds), each with and without GC.  Baseline weights are selected without and with GC
#   separately (protocol/01_prepare_imagenet64.sh).
# One seed set by default (SEEDSETS_LARGE="0 1 2" for three).  Run protocol/01_prepare_imagenet64.sh first.
source "$(dirname "$0")/lib.sh"
SEEDSETS=$SEEDSETS_LARGE
REF=refs/img64.pt
ST="--stats stats/img64.pt"
GG="--gg 0.1 --gg-interval 0.1,0.7"
MGI="--mg-interval 0.1,0.7"
MODEL="--model edm2-img64-s"
P=$PROF/img64_s
R=$RUNS/img64/s
OPT=schedules/img64_dpmpp2m
need $REF stats/img64.pt $P.pt ${P}_rho_ab2.json ${P}_gg.pt ${P}_gg_rho_ab2.json ${P}_tele.json ${P}_cas.json \
     ${P}_mg.json ${P}_mg_gc.json ${P}_pag.json ${P}_pag_gc.json ${P}_autog.json ${P}_autog_gc.json \
     stats/addim_img64_s.json ${P}_addim.json ${P}_unipc.json
jobs_begin img64

for n in $NFES; do
    for s in $LARGE_SOLVERS; do
        X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
        job $REF $R/${s}_nfe$n    $MODEL $ST --solver $s --nfe $n $X
        job $REF $R/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $X
    done
    job $REF $R/arex-ab2_nfe$n $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
        --arex-rho-from ${P}_rho_ab2.json
    job $REF $R/cab_nfe$n   $MODEL $ST --solver cab --nfe $n --grid cab_edm
    job $REF $R/addim_nfe$n $MODEL $ST --solver addim --nfe $n --addim-xvar stats/addim_img64_s.json \
        --select-from ${P}_addim.json
    job $REF $R/cas_nfe$n   $MODEL $ST --solver cas --nfe $n --select-from ${P}_cas.json
    job $REF $R/tele+dpmpp2m_nfe$n    $MODEL $ST --solver dpmpp2m --nfe $n --select-from ${P}_tele.json
    job $REF $R/tele+dpmpp2m+gc_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_tele.json
    job $REF $R/opt+dpmpp2m_nfe$n     $MODEL $ST --solver dpmpp2m --nfe $n --grid list:${OPT}_nfe$n.json
    job $REF $R/opt+dpmpp2m+gc_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n --gc --grid list:${OPT}_nfe$n.json
    # guidance
    job $REF $R/dpmpp2m+gg_nfe$n      $MODEL $ST --solver dpmpp2m --nfe $n $GG
    job $REF $R/dpmpp2m+gc+gg_nfe$n   $MODEL $ST --solver dpmpp2m --nfe $n --gc $GG
    job $REF $R/arex-ab2+gg_nfe$n     $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n $GG --profile ${P}_gg.pt \
        --arex-rho-from ${P}_gg_rho_ab2.json
    job $REF $R/dpmpp2m+mg_nfe$n      $MODEL $ST --solver dpmpp2m --nfe $n $MGI --select-from ${P}_mg.json
    job $REF $R/dpmpp2m+gc+mg_nfe$n   $MODEL $ST --solver dpmpp2m --nfe $n --gc $MGI --select-from ${P}_mg_gc.json
    job $REF $R/dpmpp2m+pag_nfe$n     $MODEL $ST --solver dpmpp2m --nfe $n --select-from ${P}_pag.json
    job $REF $R/dpmpp2m+gc+pag_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_pag_gc.json
done

# autoguidance (EDM2 FID preset); GC and GG act on the autoguided denoiser
AG="--model edm2-img64-s-autog --gnet edm2-img64-xs-autog --autog 1.7"
RA=$RUNS/img64/s-autog
for n in $NFES; do
    for s in dpmpp2m unipc heun; do
        job $REF $RA/${s}_nfe$n    $AG $ST --solver $s --nfe $n
        job $REF $RA/${s}+gc_nfe$n $AG $ST --solver $s --nfe $n --gc
    done
    job $REF $RA/dpmpp2m+gc+gg_nfe$n $AG $ST --solver dpmpp2m --nfe $n --gc $GG
    # the scale selected on held-out seeds for this NFE, without and with GC
    job $REF $RA/dpmpp2m+autogsel_nfe$n    $AG $ST --solver dpmpp2m --nfe $n --select-from ${P}_autog.json
    job $REF $RA/dpmpp2m+gc+autogsel_nfe$n $AG $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_autog_gc.json
done

# GG weight on ImageNet-64 (NFE 5 and 10, first seed set)
for n in 5 10; do
    for w in 0.05 0.2 0.3; do
        SEEDSETS=${SEEDSETS_LARGE%% *} job $REF $R-gg-w$w/dpmpp2m+gc+gg_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n \
            --gc --gg $w --gg-interval 0.1,0.7
    done
done

jobs_run
collect img64 $RUNS/img64
