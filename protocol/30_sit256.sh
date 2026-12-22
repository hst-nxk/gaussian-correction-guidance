#!/usr/bin/env bash
# SiT-XL/2 on latent ImageNet-256 (appendix "Experimental Protocol"), GC with the class-conditional latent Gaussian (d = 4096).
#   Without guidance: SIT_SOLVERS (default LARGE_SOLVERS) alone, with full GC and with GC-R (held-out rank), AREX, CAB, aDDIM, CAS, teleportation, optimised steps.
#   CFG 1.5 (the usual FID setting): the solvers with and without GC (GC center mu_c + w (mu_c - mu)), AREX-C.
#   Self-sample moments of the CFG 1.5 model (protocol/02): AREX-C as in App. B of AREX, and DPM-Solver++(2M)
#   + GC with the same Gaussian (class means of the guided samples as centers), so both use the same moments.
#   Guidance at equal NFE: GG (w = 0.1 on t in [0.1, 0.7]) alone / with GC / with AREX, mean guidance, CFG with an
#   interval, PAG; GG on top of CFG.
# Budgets NFES_LARGE (default 5 and 10).  One seed set by default (SEEDSETS_LARGE="0 1 2" for three); SIT_SOLVERS restricts the solver list.
# Run protocol/02_prepare_sit256.sh first.
source "$(dirname "$0")/lib.sh"
NFES=$NFES_LARGE
SEEDSETS=$SEEDSETS_LARGE
SIT_SOLVERS=${SIT_SOLVERS:-$LARGE_SOLVERS}
REF=refs/in256.pt
ST="--stats stats/in256_latents.pt"
GG="--gg 0.1 --gg-interval 0.1,0.7"
MGI="--mg-interval 0.1,0.7"
CFG="--cfg 1.5 --center cfg"
MODEL="--model sit-xl2-256"
P=$PROF/sit
R=$RUNS/sit256
OPT=schedules/in256_dpmpp2m
CFGS="--cfg 1.5 --center class"   # self-sample class means are already the guided ones
STS="--stats stats/in256_self_cfg1.5_$TAG.pt"
need stats/in256_self_cfg1.5_$TAG.pt ${P}_self_cfg1.5.pt ${P}_self_cfg1.5_rho_ab2.json
need $REF stats/in256_latents.pt $P.pt ${P}_rho_ab2.json ${P}_cfg1.5.pt ${P}_cfg1.5_rho_ab2.json ${P}_gg.pt \
     ${P}_gg_rho_ab2.json ${P}_tele.json ${P}_cas.json ${P}_mg.json ${P}_mg_gc.json ${P}_pag.json ${P}_pag_gc.json ${P}_cfgint.json ${P}_cfgint_gc.json stats/addim_sit.json \
     ${P}_addim.json ${P}_unipc.json
for s in $SIT_SOLVERS; do need ${P}_gcrank_$s.json ${P}_cfg1.5_gcrank_$s.json; done
jobs_begin sit256
# pipeline check: a converged ODE solution with CFG 1.5 (SiT-XL/2 reports FID 2.15 with its ODE sampler, dopri5)
job $REF $R/cfg1.5/dpmpp3m_nfe50 $MODEL $ST $CFG --solver dpmpp3m --nfe 50

for n in $NFES; do
    # without guidance
    for s in $SIT_SOLVERS; do
        X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
        job $REF $R/nog/${s}_nfe$n    $MODEL $ST --solver $s --nfe $n $X
        job $REF $R/nog/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc $X
        job $REF $R/nog/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc --select-from ${P}_gcrank_$s.json
    done
    job $REF $R/nog/arex-ab2_nfe$n $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
        --arex-rho-from ${P}_rho_ab2.json
    job $REF $R/nog/cab_nfe$n   $MODEL $ST --solver cab --nfe $n
    job $REF $R/nog/addim_nfe$n $MODEL $ST --solver addim --nfe $n --addim-xvar stats/addim_sit.json \
        --select-from ${P}_addim.json
    job $REF $R/nog/cas_nfe$n   $MODEL $ST --solver cas --nfe $n --select-from ${P}_cas.json
    job $REF $R/nog/tele+dpmpp2m_nfe$n    $MODEL $ST --solver dpmpp2m --nfe $n --select-from ${P}_tele.json
    job $REF $R/nog/tele+dpmpp2m+gc_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_tele.json
    job $REF $R/nog/opt+dpmpp2m_nfe$n     $MODEL $ST --solver dpmpp2m --nfe $n --grid list:${OPT}_nfe$n.json
    job $REF $R/nog/opt+dpmpp2m+gc_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n --gc --grid list:${OPT}_nfe$n.json
    # CFG 1.5
    for s in $SIT_SOLVERS; do
        X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
        job $REF $R/cfg1.5/${s}_nfe$n    $MODEL $ST $CFG --solver $s --nfe $n $X
        job $REF $R/cfg1.5/${s}+gc_nfe$n $MODEL $ST $CFG --solver $s --nfe $n --gc $X
        job $REF $R/cfg1.5/${s}+gc-rsel_nfe$n $MODEL $ST $CFG --solver $s --nfe $n --gc \
            --select-from ${P}_cfg1.5_gcrank_$s.json
    done
    job $REF $R/cfg1.5/arex-c-ab2_nfe$n $MODEL $ST $CFG --solver arex --arex-scheme ab2 --arex-center alpha --nfe $n \
        --profile ${P}_cfg1.5.pt --arex-rho-from ${P}_cfg1.5_rho_ab2.json
    job $REF $R/cfg1.5/dpmpp2m+gc+gg_nfe$n $MODEL $ST $CFG --solver dpmpp2m --nfe $n --gc $GG
    job $REF $R/cfg1.5/arex-c-ab2-self_nfe$n $MODEL $STS $CFGS --solver arex --arex-scheme ab2 --arex-center alpha \
        --nfe $n --profile ${P}_self_cfg1.5.pt --arex-rho-from ${P}_self_cfg1.5_rho_ab2.json
    job $REF $R/cfg1.5/dpmpp2m+gc-self_nfe$n $MODEL $STS --cfg 1.5 --center class --solver dpmpp2m --nfe $n --gc
    job $REF $R/cfg1.5/dpmpp2m+gc-classcenter_nfe$n $MODEL $ST --cfg 1.5 --center class --solver dpmpp2m --nfe $n --gc
    # guidance at equal NFE
    job $REF $R/guid/dpmpp2m+gg_nfe$n      $MODEL $ST --solver dpmpp2m --nfe $n $GG
    job $REF $R/guid/dpmpp2m+gc+gg_nfe$n   $MODEL $ST --solver dpmpp2m --nfe $n --gc $GG
    job $REF $R/guid/arex-ab2+gg_nfe$n     $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n $GG \
        --profile ${P}_gg.pt --arex-rho-from ${P}_gg_rho_ab2.json
    job $REF $R/guid/dpmpp2m+gc+mg_nfe$n   $MODEL $ST --solver dpmpp2m --nfe $n --gc $MGI --select-from ${P}_mg_gc.json
    job $REF $R/guid/dpmpp2m+cfgint_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n --center cfg \
        --select-from ${P}_cfgint.json
    job $REF $R/guid/dpmpp2m+gc+cfgint_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc --center cfg \
        --select-from ${P}_cfgint_gc.json
    job $REF $R/guid/dpmpp2m+pag_nfe$n     $MODEL $ST --solver dpmpp2m --nfe $n --select-from ${P}_pag.json
    job $REF $R/guid/dpmpp2m+gc+pag_nfe$n  $MODEL $ST --solver dpmpp2m --nfe $n --gc --select-from ${P}_pag_gc.json
done

jobs_run
collect sit256 $RUNS/sit256
