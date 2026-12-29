#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in mini|q25|mis|ll|q38) ;; *) exit 2 ;; esac
spec="$1=$2"
export CAP="${CAP:-.17}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2 EVAL_BATCH=2 MAPBATCH=12
test -s "$1"_const25.pt
test -s "$MATH32"
test -s "$DEFECT_ROOT/defect/attention/kernels.py"
test -s "$1"_def18.csv
if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv; fi
mkdir -p measure38
test -s "measure38/$1"_layout.csv
mkdir -p measure40
for kind in fit exam math; do python score40.py "$spec" "$kind"; done
python tail40.py "$spec"
python joint40.py "$spec"
