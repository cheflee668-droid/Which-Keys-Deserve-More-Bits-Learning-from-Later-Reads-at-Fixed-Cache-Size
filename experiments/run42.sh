#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in mini|q25|mis|ll|q38) ;; *) exit 2 ;; esac
spec="$1=$2"
export CAP="${CAP:-.88}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2 EVAL_BATCH=2 MAPBATCH=12
test -s "$1"_const25.pt
test -s "$MATH32"
test -s "$DEFECT_ROOT/defect/attention/kernels.py"
test -s "$1"_def18.csv
if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv; fi
mkdir -p measure38
test -s "measure38/$1"_layout.csv
test -s "measure40/$1"_cost40.csv
mkdir -p measure41
mkdir -p measure42
export GBS=16
run() { python "$1"42.py "$spec"; }
case "$1" in
  ll|mis) test -s public39/eval_synthetic_constants.py ;;
esac
for stage in common long; do run "$stage"; done
case "$1" in
  q25) for stage in new value vsite local; do run "$stage"; done ;;
  mini) run peak ;;
  ll|mis)
    run peak
    if [[ "$1" == ll ]]; then run gsm; run extend
    else
      # The split run uses device 1 for part of the decoder and requires two GPUs.
      run split
    fi
    run ruler
    run bench ;;
esac
