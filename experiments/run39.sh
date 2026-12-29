#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in mini|q25|mis|ll|q38) ;; *) exit 2 ;; esac
spec="$1=$2"
export CAP="${CAP:-.70}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2 EVAL_BATCH=2 MAPBATCH=12
test -s "$1"_const25.pt
test -s "$MATH32"
test -s "$DEFECT_ROOT/defect/attention/kernels.py"
test -s "$1"_def18.csv
if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv; fi
mkdir -p measure38
mkdir -p measure39
test -s "measure38/$1"_layout.csv
python fetch39.py
python cover39.py "$spec" exam
python cover39.py "$spec" math
if [[ "$1" == ll || "$1" == mini ]]; then python letter39.py "$spec"; fi
for s in tail recall kivi ktail krecall kletter hqq htail hrecall hletter; do python "$s"39.py "$spec"; done
if [[ "$1" == ll ]];then python space39.py "$spec";fi
if [[ "$1" == mis || "$1" == q25 ]];then
  python refit39.py "$spec"
  python span39.py "$spec"
fi
if [[ "$1" == mini ]]; then
  python ruler39.py "$spec" 8192 32 0 1
  python ruler39.py "$spec" 32768 32 0 2
  python ruler39.py "$spec" 32768 32 1 2
  python uuid39.py
  export ROUNDS=5
  python timer39.py "$spec"
  python alltimes39.py "$spec"
fi
