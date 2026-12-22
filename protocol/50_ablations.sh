#!/usr/bin/env bash
# Ablations (appendix "Ablations") on CIFAR-10 (EDM uncond-VP; class-conditional Gaussian on cond-VP) and, with IN64_ABL=1,
# the covariance model on ImageNet-64.  ANFES="5 10" (default) sets the NFE budgets.
#   covariance model of GC (isotropic, diagonal, DCT, low-rank k in {64, 256, 1024}, full), number of fitting
#   images, Gaussian start, GG weight and interval, GC with stochastic DDIM, the end of the grid (EDM's final
#   step to s = 0, with and without its correction, against N intervals to s_min), rho = 7 time steps for the
#   solvers that default to logSNR, class-conditional vs unconditional Gaussian.
source "$(dirname "$0")/lib.sh"
ANFES=${ANFES:-"5 10"}
# ablations compare rows within their own tables: one seed set of ABL_NSAMP samples (10k), as is usual
NSAMP=${ABL_NSAMP:-10000}
SEEDSETS=${ABL_SEEDSETS:-"0"}
SEEDSETS_LARGE=$SEEDSETS
REF=refs/cifar10.pt
ST="--stats stats/cifar10.pt"
need $REF stats/cifar10.pt
jobs_begin ablations

MODEL="--model edm-cifar10-uncond-vp"
R=$RUNS/ablations/cifar10_uvp
for n in $ANFES; do
    B="--solver dpmpp2m --nfe $n --gc"
    job $REF $R/base/dpmpp2m_nfe$n $MODEL $ST --solver dpmpp2m --nfe $n      # the same sample size without GC
    # covariance model and number of fitting images: on the configuration where the held-out selection keeps full
    # GC in both draws (UniPC bh1 at 5 NFE, DEIS at 10 NFE), not on DPM-Solver++(2M), where full GC hurts at 5 NFE
    case $n in 5) C="unipc --variant bh1"; c=unipc-bh1 ;; 10) C=deis; c=deis ;; *) C=dpmpp2m; c=dpmpp2m ;; esac
    BC="--solver $C --nfe $n --gc"
    [ "$c" != dpmpp2m ] && job $REF $R/base/${c}_nfe$n $MODEL $ST --solver $C --nfe $n
    for g in iso diag dct full; do
        job $REF $R/cov-$g/${c}+gc_nfe$n $MODEL $ST --gauss $g $BC
    done
    for k in 64 256 1024; do
        job $REF $R/cov-lowrank$k/${c}+gc_nfe$n $MODEL $ST --gauss lowrank --rank $k $BC
    done
    for m in 500 2000 10000; do
        need stats/cifar10_n$m.pt
        job $REF $R/fit-n$m/${c}+gc_nfe$n $MODEL --stats stats/cifar10_n$m.pt $BC
    done
    job $REF $R/gstart/dpmpp2m_nfe$n    $MODEL $ST --solver dpmpp2m --nfe $n --prior gauss
    job $REF $R/gstart/dpmpp2m+gc_nfe$n $MODEL $ST $B --prior gauss
    job $REF $R/gstart/unipc+gc_nfe$n   $MODEL $ST --solver unipc --nfe $n --gc --prior gauss
    # the same at the same sample size with the model's prior and without GG: the references of the Gaussian-start
    # and GG rows (added after the first run; --skip-existing reruns only these)
    job $REF $R/base/dpmpp2m+gc_nfe$n $MODEL $ST $B
    job $REF $R/base/unipc_nfe$n      $MODEL $ST --solver unipc --nfe $n
    job $REF $R/base/unipc+gc_nfe$n   $MODEL $ST --solver unipc --nfe $n --gc
    for w in 0.05 0.1 0.2 0.3 0.5; do
        job $REF $R/gg-w$w/dpmpp2m+gc+gg_nfe$n $MODEL $ST $B --gg $w --gg-interval 0.1,0.7
    done
    for iv in 0,1 0.1,1 0.2,0.6 0.3,0.9; do
        job $REF $R/gg-t$iv/dpmpp2m+gc+gg_nfe$n $MODEL $ST $B --gg 0.1 --gg-interval $iv
    done
    for eta in 0.5 1; do
        job $REF $R/sde/ddim_eta${eta}_nfe$n    $MODEL $ST --solver ddim_eta --eta $eta --nfe $n
        job $REF $R/sde/ddim_eta${eta}+gc_nfe$n $MODEL $ST --solver ddim_eta --eta $eta --nfe $n --gc
    done
    for s in dpmpp2m unipc; do
        # grid ending at 0 (EDM's sampler: the last evaluation at s_min, then a step to 0), with and without GC on it
        job $REF $R/end-zero/${s}_nfe$n     $MODEL $ST --solver $s --nfe $n --grid-end zero
        job $REF $R/end-zero/${s}+gc_nfe$n  $MODEL $ST --solver $s --nfe $n --gc --grid-end zero
        job $REF $R/end-zero/${s}+gcF_nfe$n $MODEL $ST --solver $s --nfe $n --gc --gc-final --grid-end zero
        # EDM's rho = 7 polynomial instead of their default logSNR grid
        job $REF $R/grid-edm/${s}_nfe$n    $MODEL $ST --solver $s --nfe $n --grid edm
        job $REF $R/grid-edm/${s}+gc_nfe$n $MODEL $ST --solver $s --nfe $n --gc --grid edm
    done
    hn=$((n - 1 + n % 2))     # odd budget: Heun's grid ends with EDM's Euler step to 0
    job $REF $R/gc-final/heun+gcF_nfe$hn $MODEL $ST --solver heun --nfe $hn --gc --gc-final
    job $REF $R/gc-final/heun_nfe$hn     $MODEL $ST --solver heun --nfe $hn
    job $REF $R/gc-final/heun+gc_nfe$hn  $MODEL $ST --solver heun --nfe $hn --gc
done

# class-conditional model: the class-conditional Gaussian (class means, within-class covariance) vs the unconditional
MODEL="--model edm-cifar10-cond-vp"
R=$RUNS/ablations/cifar10_cvp
for n in $ANFES; do
    for c in yes no; do
        job $REF $R/gauss-cond-$c/dpmpp2m+gc_nfe$n    $MODEL $ST --gauss-cond $c --solver dpmpp2m --nfe $n --gc
        job $REF $R/gauss-cond-$c/dpmpp2m+gc+gg_nfe$n $MODEL $ST --gauss-cond $c --solver dpmpp2m --nfe $n --gc \
            --gg 0.1 --gg-interval 0.1,0.7
    done
done

# ImageNet-64: covariance model of full GC (one seed set).  Off by default (IN64_ABL=1 to run): full GC raises the
# FID of every solver on ImageNet-64 at 5 and 10 NFE, so this ablation would compare variants of a configuration
# that is not used; GC-R (--gc-rank) assumes eigenvalues sorted in decreasing order, which holds only for --gauss full.
if [ "${IN64_ABL:-0}" = 1 ] && [ -f stats/img64.pt ] && [ -f refs/img64.pt ]; then
    MODEL="--model edm2-img64-s"
    R=$RUNS/ablations/img64_s
    for n in $ANFES; do
        B="--solver dpmpp2m --nfe $n --gc"
        SEEDSETS=${SEEDSETS_LARGE%% *} job refs/img64.pt $R/base/dpmpp2m_nfe$n $MODEL --stats stats/img64.pt \
            --solver dpmpp2m --nfe $n
        for g in iso diag dct full; do
            SEEDSETS=${SEEDSETS_LARGE%% *} job refs/img64.pt $R/cov-$g/dpmpp2m+gc_nfe$n $MODEL --stats stats/img64.pt \
                --gauss $g $B
        done
        for k in 512 2048; do
            SEEDSETS=${SEEDSETS_LARGE%% *} job refs/img64.pt $R/cov-lowrank$k/dpmpp2m+gc_nfe$n $MODEL \
                --stats stats/img64.pt --gauss lowrank --rank $k $B
        done
    done
fi

jobs_run
collect ablations $RUNS/ablations
