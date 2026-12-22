#!/usr/bin/env bash
# ImageNet-64 study with EDM2-S (appendix "Experimental Protocol"), GC with the class-conditional full-covariance Gaussian (d = 12288).
#   Unguided EDM2-S (FID preset, EMA 0.075): LARGE_SOLVERS (default DPM-Solver++(2M) and (3M), UniPC, DEIS, iPNDM)
#   alone, with full GC and with GC-R (rank selected on held-out seeds), and the baselines (AREX-AB2 / AB3, CAB,
#   aDDIM, CAS, teleportation, Gaussian-optimised steps).
#   Guidance at equal NFE: GG (w = 0.1 on t in [0.1, 0.7]) alone / with GC / with AREX, mean guidance, PAG, and
#   autoguidance (EDM2's FID preset: S at EMA 0.045 guided by XS at EMA 0.110, scale 1.7, and the scale selected on
#   held-out seeds), with and without GC.  Baseline weights are selected without and with GC separately.
# Budgets NFES_LARGE (default 5 and 10); one seed set by default (SEEDSETS_LARGE="0 1 2" for three).
# Run protocol/01_prepare_imagenet64.sh first.
source "$(dirname "$0")/lib.sh"
NFES=$NFES_LARGE
SEEDSETS=$SEEDSETS_LARGE
REF=refs/img64.pt
ST="--stats stats/img64.pt"
GG="--gg 0.1 --gg-interval 0.1,0.7"
MGI="--mg-interval 0.1,0.7"
MODEL="--model edm2-img64-s"
P=$PROF/img64_s
R=$RUNS/img64/s
OPT=schedules/img64_dpmpp2m
need $REF stats/img64.pt $P.pt ${P}_rho_ab2.json ${P}_rho_ab3.json ${P}_gg.pt ${P}_gg_rho_ab2.json ${P}_tele.json \
     ${P}_cas.json ${P}_mg.json ${P}_mg_gc.json ${P}_pag.json ${P}_pag_gc.json ${P}_autog.json ${P}_autog_gc.json \
     stats/addim_img64_s.json ${P}_addim.json ${P}_unipc.json
for s in $LARGE_SOLVERS; do need ${P}_gcrank_$s.json; done
jobs_begin img64
# pipeline check against the published FID of EDM2-S (FID preset, 1.58 with EDM2's 2nd-order sampler, 32 steps =
# 63 NFE): Heun with an odd budget is that sampler (31 Heun steps on rho = 7 and a final Euler step to 0)
job $REF $R/heun_nfe63 $MODEL $ST --solver heun --nfe 63

for n in $NFES; do
    for s in $LARGE_SOLVERS; do
        X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
        job $REF $R/${s}_nfe$n         $MODEL $ST --solver $s --nfe $n $X
        job $REF $R/${s}+gc_nfe$n      $MODEL $ST --solver $s --nfe $n --gc $X
        job $REF $R/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc --select-from ${P}_gcrank_$s.json
    done
    for sc in ab2 ab3; do
        job $REF $R/arex-${sc}_nfe$n $MODEL $ST --solver arex --arex-scheme $sc --nfe $n --profile $P.pt \
            --arex-rho-from ${P}_rho_$sc.json
    done
    job $REF $R/cab_nfe$n   $MODEL $ST --solver cab --nfe $n --grid cab_edm
    job $REF $R/addim_nfe$n $MODEL $ST --solver addim --nfe $n --addim-xvar stats/addim_img64_s.json \
        --select-from ${P}_addim.json
    job $REF $R/cas_nfe$n   $MODEL $ST --solver cas --nfe $n --select-from ${P}_cas.json
    job $REF $R/tele+dpmpp2m_nfe$n    $MODEL $ST --solver dpmpp2m --nfe $n --select-from ${P}_tele.json
    job $REF $R/tele+dpmpp2m+gc_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_tele.json
    job $REF $R/opt+dpmpp2m_nfe$n     $MODEL $ST --solver dpmpp2m --nfe $n --grid list:${OPT}_nfe$n.json
    job $REF $R/opt+dpmpp2m+gc_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n --gc --grid list:${OPT}_nfe$n.json
    # guidance (GG on top of GC-R uses the rank selected without guidance)
    job $REF $R/dpmpp2m+gg_nfe$n         $MODEL $ST --solver dpmpp2m --nfe $n $GG
    job $REF $R/dpmpp2m+gc+gg_nfe$n      $MODEL $ST --solver dpmpp2m --nfe $n --gc $GG
    job $REF $R/dpmpp2m+gc-rsel+gg_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc $GG \
        --select-from ${P}_gcrank_dpmpp2m.json
    job $REF $R/arex-ab2+gg_nfe$n        $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n $GG --profile ${P}_gg.pt \
        --arex-rho-from ${P}_gg_rho_ab2.json
    job $REF $R/dpmpp2m+mg_nfe$n      $MODEL $ST --solver dpmpp2m --nfe $n $MGI --select-from ${P}_mg.json
    job $REF $R/dpmpp2m+gc+mg_nfe$n   $MODEL $ST --solver dpmpp2m --nfe $n --gc $MGI --select-from ${P}_mg_gc.json
    job $REF $R/dpmpp2m+pag_nfe$n     $MODEL $ST --solver dpmpp2m --nfe $n --select-from ${P}_pag.json
    job $REF $R/dpmpp2m+gc+pag_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_pag_gc.json
done

# autoguidance (EDM2 FID preset); GC, GC-R (rank selected without guidance) and GG act on the autoguided denoiser
AG="--model edm2-img64-s-autog --gnet edm2-img64-xs-autog --autog 1.7"
RA=$RUNS/img64/s-autog
for n in $NFES; do
    for s in dpmpp2m unipc; do
        X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
        job $REF $RA/${s}_nfe$n         $AG $ST --solver $s --nfe $n $X
        job $REF $RA/${s}+gc_nfe$n      $AG $ST --solver $s --nfe $n --gc $X
        job $REF $RA/${s}+gc-rsel_nfe$n $AG $ST --solver $s --nfe $n --gc --select-from ${P}_gcrank_$s.json
    done
    job $REF $RA/dpmpp2m+gc+gg_nfe$n $AG $ST --solver dpmpp2m --nfe $n --gc $GG
    # the scale selected on held-out seeds for this NFE, without and with GC
    job $REF $RA/dpmpp2m+autogsel_nfe$n    $AG $ST --solver dpmpp2m --nfe $n --select-from ${P}_autog.json
    job $REF $RA/dpmpp2m+gc+autogsel_nfe$n $AG $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_autog_gc.json
done

jobs_run
collect img64 $RUNS/img64
