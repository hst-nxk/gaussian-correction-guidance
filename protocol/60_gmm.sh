#!/usr/bin/env bash
# Gaussian mixtures with exact denoisers (CPU, float64): the error of the solvers with and without GC as the
# non-Gaussian remainder grows, with the remainder statistics of Prop. A.1.
source "$(dirname "$0")/lib.sh"
now python scripts/gmm_gc_error.py --d 16 --out results/gmm_gc_error_d16.json
now python scripts/gmm_gc_error.py --d 64 --n 256 --out results/gmm_gc_error_d64.json
