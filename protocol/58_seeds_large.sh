#!/usr/bin/env bash
# Two further 50k seed sets (SEEDSETS_EXTRA, default "1 2") for the headline rows on ImageNet-64 and SiT-XL/2, so that
# these rows report the mean and standard deviation over three sets as the CIFAR-10 main table does
# (scripts/collect_results.py merges the sets).  Same selections (R, UniPC variant, AREX node, CFG interval) as the
# first set; nothing is reselected.
#   SiT-XL/2, CFG 1.5 (5 and 10 NFE): UniPC alone and with GC-R, AREX-C with both moment estimates.
#   SiT-XL/2, CFG with an interval (5 and 10 NFE): DPM-Solver++(2M) alone and with full GC.
#   ImageNet-64, EDM2-S (10 NFE): UniPC, DPM-Solver++(3M) and iPNDM alone and with GC-R, AREX-AB2, CAB.
#   SEED_PARTS (default "sit img64") restricts the parts, e.g. SEED_PARTS=sit.
#   DRY=1 bash protocol/58_seeds_large.sh ;  bash protocol/58_seeds_large.sh
source "$(dirname "$0")/lib.sh"
SEED_PARTS=${SEED_PARTS:-"sit img64"}
SEEDSETS=$SEEDSETS_EXTRA
jobs_begin seeds_large

case " $SEED_PARTS " in *" sit "*)
    REF=refs/in256.pt
    ST="--stats stats/in256_latents.pt"
    STS="--stats stats/in256_self_cfg1.5_$TAG.pt"
    CFG="--cfg 1.5 --center cfg"
    MODEL="--model sit-xl2-256"
    P=$PROF/sit
    R=$RUNS/sit256
    need $REF stats/in256_latents.pt stats/in256_self_cfg1.5_$TAG.pt ${P}_unipc.json ${P}_cfg1.5_gcrank_unipc.json \
         ${P}_cfg1.5.pt ${P}_cfg1.5_rho_ab2.json ${P}_self_cfg1.5.pt ${P}_self_cfg1.5_rho_ab2.json \
         ${P}_cfgint.json ${P}_cfgint_gc.json
    for n in 5 10; do
        job $REF $R/cfg1.5/unipc_nfe$n $MODEL $ST $CFG --solver unipc --nfe $n --select-from ${P}_unipc.json
        job $REF $R/cfg1.5/unipc+gc-rsel_nfe$n $MODEL $ST $CFG --solver unipc --nfe $n --gc \
            --select-from ${P}_cfg1.5_gcrank_unipc.json
        job $REF $R/cfg1.5/arex-c-ab2_nfe$n $MODEL $ST $CFG --solver arex --arex-scheme ab2 --arex-center alpha \
            --nfe $n --profile ${P}_cfg1.5.pt --arex-rho-from ${P}_cfg1.5_rho_ab2.json
        job $REF $R/cfg1.5/arex-c-ab2-self_nfe$n $MODEL $STS --cfg 1.5 --center class --solver arex --arex-scheme ab2 \
            --arex-center alpha --nfe $n --profile ${P}_self_cfg1.5.pt --arex-rho-from ${P}_self_cfg1.5_rho_ab2.json
        job $REF $R/guid/dpmpp2m+cfgint_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --center cfg \
            --select-from ${P}_cfgint.json
        job $REF $R/guid/dpmpp2m+gc+cfgint_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --gc --center cfg \
            --select-from ${P}_cfgint_gc.json
    done
;; esac

case " $SEED_PARTS " in *" img64 "*)
    REF=refs/img64.pt
    ST="--stats stats/img64.pt"
    MODEL="--model edm2-img64-s"
    P=$PROF/img64_s
    R=$RUNS/img64/s
    need $REF stats/img64.pt $P.pt ${P}_rho_ab2.json ${P}_unipc.json
    for s in unipc dpmpp3m ipndm; do need ${P}_gcrank_$s.json; done
    n=10
    for s in unipc dpmpp3m ipndm; do
        X=""; [ $s = unipc ] && X="--select-from ${P}_unipc.json"
        job $REF $R/${s}_nfe$n         $MODEL $ST --solver $s --nfe $n $X
        job $REF $R/${s}+gc-rsel_nfe$n $MODEL $ST --solver $s --nfe $n --gc --select-from ${P}_gcrank_$s.json
    done
    job $REF $R/arex-ab2_nfe$n $MODEL $ST --solver arex --arex-scheme ab2 --nfe $n --profile $P.pt \
        --arex-rho-from ${P}_rho_ab2.json
    job $REF $R/cab_nfe$n $MODEL $ST --solver cab --nfe $n --grid cab_edm
;; esac

jobs_run
case " $SEED_PARTS " in *" sit "*) collect sit256 $RUNS/sit256 ;; esac
case " $SEED_PARTS " in *" img64 "*) collect img64 $RUNS/img64 ;; esac
