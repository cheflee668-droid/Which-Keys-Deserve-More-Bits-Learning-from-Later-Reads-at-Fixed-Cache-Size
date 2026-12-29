#!/usr/bin/env bash
# Run from the complete repository. Preserves the archived measurements.
set -euo pipefail
cd "$(dirname "$0")/.."
label="${1:?expected mini, q25, q38, mis or ll}"
model="${2:?absolute path to checkpoint}"
case "$label" in mini|q25|q38|mis|ll) ;; *) exit 2 ;; esac
test -s "$model/config.json"
test -s "measure41/${label}_chan41.pt"
test -s "measure41/${label}_alloc41.pt"
test -s "${label}_def18.csv"
test -s "pro10_sample.csv"
test -s "test-00000-of-00001.parquet"
test -s "validation-00000-of-00001.parquet"
test -s "gsm.parquet"
export PYTHONPATH="$PWD:$PWD/revision50${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export DEFECT_ROOT="${DEFECT_ROOT:-$PWD/Defect18}"
export BATCH=2 EVAL_BATCH=2 MAPBATCH=12 CAP="${CAP:-.50}" STREAMS=64
test -s "$DEFECT_ROOT/defect/attention/kernels.py"
spec="$label=$model"
python -u revision50/run50.py "$spec"
python -u revision50/hybrid50.py "$spec"
python -u revision50/refit50.py "$spec" 512
python -u revision50/profile50.py "$spec"
if [[ "$label" == q25 ]]; then
  python -u revision50/legacy50.py "$spec"
fi
if [[ "$label" == mini ]]; then
  export GBS=32 MAX_CONTEXT=8192
  python -u revision50/math50.py "$spec"
  python -u revision50/uuid50.py "$spec" 8192 128
  if awk -F, 'NR>1 && $6 == 0 { found=1 } END { exit !found }' measure50/mini_gsm50.csv; then
    python -u revision50/replay50.py "$spec"
    python -u revision50/extend50.py "$spec"
  fi
fi
