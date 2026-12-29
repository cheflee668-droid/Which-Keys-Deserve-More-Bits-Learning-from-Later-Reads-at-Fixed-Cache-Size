#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in mini|q25|mis|ll|q38) ;; *) exit 2 ;; esac
spec="$1=$2"
export CAP="${CAP:-.45}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2 EVAL_BATCH=2 MAPBATCH=12
test -s "$1"_const25.pt
test -s "$MATH32"
test -s "$DEFECT_ROOT/defect/attention/kernels.py"
test -s "$1"_def18.csv
if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv; fi
mkdir -p measure38
if [[ "$1" != ll ]]; then python pilot38.py "$spec"; fi
for step in plan38 held38 same38 ablate38 order38 math38; do python "$step.py" "$spec"; done
if [[ "$1" == mis || "$1" == q25 || "$1" == q38 ]]; then
  for step in choice38 recall38 ranks38 tail38; do python "$step.py" "$spec"; done
fi
if [[ "$1" == mini || "$1" == q25 ]]; then python time38.py "$spec"; fi
if [[ "$1" == mini ]]; then
  for b in 1 4; do ROUNDS=5 BS="$b" python bench38.py "$spec"; done
  python gsm38.py "$spec"
  python checked38.py "$spec"
fi
