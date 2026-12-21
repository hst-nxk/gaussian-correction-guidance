#!/usr/bin/env bash
# Guidance weight sweeps (reviewer question: GG against practical guidance at equal network calls and comparable
# precision-recall operating points).  FID, FD_DINOv2, precision and recall on the first CURVE_NSAMP evaluation seeds
# (default 10k, shared by all runs), DPM-Solver++(2M), no held-out selection: every weight is a point of a curve.
#   ImageNet-64 (EDM2-S): GG at 10 NFE (10 network calls), alone and with GC-R; PAG and autoguidance at 5 NFE
#                         (10 calls, as GG at 10 NFE) and at 10 NFE (20 calls).
#   SiT-XL/2:             GG with full GC at 10 NFE (10 calls); CFG at 5 NFE (10 calls); CFG with the guidance
#                         interval selected at 5 NFE (preset 4, 8 calls).
# Results: results/curves_img64_<TAG>.{md,csv}, results/curves_sit_<TAG>.{md,csv}.
#   CURVE_NSAMP=10000   samples per point
#   CURVE_PARTS="img64 sit" restricts the parts
#   DRY=1 bash protocol/61_guidance_curves.sh ;  bash protocol/61_guidance_curves.sh
source "$(dirname "$0")/lib.sh"
NSAMP=${CURVE_NSAMP:-10000}
SEEDSETS="0"
CURVE_PARTS=${CURVE_PARTS:-"img64 sit"}
GG_WEIGHTS=${GG_WEIGHTS:-"0.05 0.1 0.2 0.4"}
jobs_begin curves

case " $CURVE_PARTS " in *" img64 "*)
    REF=refs/img64.pt
    ST="--stats stats/img64.pt"
    MODEL="--model edm2-img64-s"
    AG="--model edm2-img64-s-autog --gnet edm2-img64-xs-autog"
    P=$PROF/img64_s
    R=$RUNS/curves/img64
    need $REF stats/img64.pt ${P}_gcrank_dpmpp2m.json
    GCR="--gc --select-from ${P}_gcrank_dpmpp2m.json"
    job $REF $R/dpmpp2m_nfe10          $MODEL $ST --solver dpmpp2m --nfe 10
    job $REF $R/dpmpp2m+gc-rsel_nfe10  $MODEL $ST --solver dpmpp2m --nfe 10 $GCR
    for w in $GG_WEIGHTS; do
        job $REF $R/dpmpp2m+gg${w}_nfe10         $MODEL $ST --solver dpmpp2m --nfe 10 --gg $w --gg-interval 0.1,0.7
        job $REF $R/dpmpp2m+gc-rsel+gg${w}_nfe10 $MODEL $ST --solver dpmpp2m --nfe 10 $GCR --gg $w --gg-interval 0.1,0.7
    done
    for n in 5 10; do
        for w in 0.25 0.5 1 2; do
            job $REF $R/dpmpp2m+pag${w}_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n --pag $w
        done
        # the held-out selection took the largest scale of its grid (2.5) at both NFE, so the curve extends past it
        for g in 1.3 1.7 2.5 3.5; do
            job $REF $R/dpmpp2m+autog${g}_nfe$n $AG $ST --solver dpmpp2m --nfe $n --autog $g
        done
    done
;; esac

case " $CURVE_PARTS " in *" sit "*)
    REF=refs/in256.pt
    ST="--stats stats/in256_latents.pt"
    MODEL="--model sit-xl2-256"
    R=$RUNS/curves/sit
    need $REF stats/in256_latents.pt
    job $REF $R/dpmpp2m+gc_nfe10 $MODEL $ST --solver dpmpp2m --nfe 10 --gc
    for w in $GG_WEIGHTS; do
        job $REF $R/dpmpp2m+gc+gg${w}_nfe10 $MODEL $ST --solver dpmpp2m --nfe 10 --gc --gg $w --gg-interval 0.1,0.7
    done
    for c in 1.25 1.5 2 3; do
        job $REF $R/dpmpp2m+cfg${c}_nfe5 $MODEL $ST --solver dpmpp2m --nfe 5 --cfg $c --center cfg
    done
    for c in 2 3 4 5; do
        job $REF $R/dpmpp2m+cfgint${c}_nfe5 $MODEL $ST --solver dpmpp2m --nfe 5 --cfg $c --cfg-interval-preset 4 \
            --center cfg
    done
;; esac

jobs_run
case " $CURVE_PARTS " in *" img64 "*) collect curves_img64 $RUNS/curves/img64 ;; esac
case " $CURVE_PARTS " in *" sit "*) collect curves_sit $RUNS/curves/sit ;; esac
