#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in mini|q25|ll|q38) ;; *) exit 2 ;; esac
spec="$1=$2"
export CAP="${CAP:-.55}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2 EVAL_BATCH=4 MAPBATCH=12
test -s "$MATH32"
test -s "$DEFECT_ROOT/defect/attention/kernels.py"
test -s "$1"_def18.csv
if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv;fi
mkdir -p measure36
python cal36.py "$spec"
python read36.py "$spec"
python stress36.py "$spec"
python combo36.py "$spec"
if [[ "$1" == q25 || "$1" == q38 ]];then python dense36.py "$spec";fi
