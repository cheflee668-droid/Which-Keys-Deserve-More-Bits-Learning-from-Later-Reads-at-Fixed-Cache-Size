#!/usr/bin/env bash
# Launch from experiments/ after staging the inputs listed in revision/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
tag="${1:?use ll or mis}"
case "$tag" in
  ll|mis) ;;
  *) echo 'Expected ll or mis' >&2; exit 2 ;;
esac
model="${2:?local checkpoint for the selected model}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OTHER_MODEL="${3:?path to the other tokenizer directory}"
export OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CAP="${CAP:-.42}" BATCH=2 EVAL_BATCH=2 MAPBATCH=12 STREAMS=64
export DEFECT_ROOT="${DEFECT_ROOT:-$PWD/Defect18}" T49=both
test -s "$model/config.json"
test -s "$OTHER_MODEL/tokenizer.json"
test -s "$tag"_const25.pt
test -s "$tag"_def18.csv
test -s "$DEFECT_ROOT/defect/attention/kernels.py"
test -s "measure41/${tag}_chan41.pt"
test -s "measure41/${tag}_alloc41.pt"
if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv; fi
if compgen -G "measure49/${tag}_*.csv" >/dev/null; then
  echo "Please use a fresh GPU working copy for this tag." >&2
  exit 1
fi
for program in control49 suffix49 rolling49 attnpaired49 first49 binary49 choice49; do
  python -u "revision/$program.py" "$tag=$model"
done
