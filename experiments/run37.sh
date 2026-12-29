#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in mini|old|q25|mis|ll|q38|q14) ;; *) exit 2 ;; esac
spec="$1=$2"
export CAP="${CAP:-.45}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2 EVAL_BATCH=2 MAPBATCH=12
test -s "$1"_const25.pt
mkdir -p measure37
for step in check37 sink37 native37 jointpanel37; do python "$step.py" "$spec"; done
if [[ "$1" == mis || "$1" == q25 || "$1" == q38 ]];then
  test -s "$MATH32"
  test -s "$DEFECT_ROOT/defect/attention/kernels.py"
  test -s "$1"_def18.csv
  if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv; fi
  if [[ "$1" == mis ]]; then
    for step in mread37 extra37 mcombo37; do python "$step.py" "$spec"; done
  fi
  for step in exam37 control37 causal37; do python "$step.py" "$spec"; done
fi
