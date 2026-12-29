#!/usr/bin/env bash
# After the documented input staging, calibration and prior stages, in a separate replay copy.
set -euo pipefail
cd "$(dirname "$0")"
id="$1"
spec="$1=$2"
case "$id" in
  mini|ll|q25|q38) ;;
  *) echo 'Pass mini, ll, q25 or q38 and the local checkpoint directory.' >&2; exit 2 ;;
esac
export CAP=.34 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 STREAMS=64 BATCH=2 MAPBATCH=12 EVAL_BATCH=4
test -s "$MATH32"
test -s "$DEFECT_ROOT/defect/attention/kernels.py"
if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv; fi
test -s mmlu10.parquet
test -s Tiny1600.txt.gz
test -s "$id"_def18.csv
methods=(Odds Rank MSE GainRank sinkK sinkKV D64 F ref)
plain=(Odds Rank MSE GainRank)
if [[ "$id" == mini || "$id" == q38 ]]; then plain+=(sinkK sinkKV); fi
python guard32.py "$spec" story "${methods[@]}"
python math32.py "$spec" "${methods[@]}"
python guard32.py "$spec" text "${plain[@]}"
for ds in mathV textV storyV; do
    python trade32.py "$spec" "$ds" Joint vRank vOnly
done
python trade32.py "$spec" exam Joint vRank vOnly Odds Rank MSE sinkK sinkKV D64 F ref
python inspect32.py "$spec"
if [[ "$id" == q25 || "$id" == q38 ]]; then
    CAP=.4 python needle32.py "$spec" 12 Odds Rank MSE sinkK F
    CAP=.4 python joint32.py "$spec" 12 Joint vOnly vRank
fi
if [[ "$id" == mini || "$id" == q25 ]]; then
    CAP=.90 python bench32.py "$spec" 1
    if [[ "$id" == mini ]]; then CAP=.90 python bench32.py "$spec" 4; fi
fi
