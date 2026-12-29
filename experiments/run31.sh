#!/usr/bin/env bash
# Run in a separate replay copy, after input staging and calibration.
set -euo pipefail
cd "$(dirname "$0")"
id="$1"
spec="$1=$2"
export CAP=.33 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2 EVAL_BATCH=4 MAPBATCH=9
case "$id" in
  mini|old|q25|mis|ll|q38|q14) ;;
  *) echo 'Expected mini, old, q25, mis, ll, q38 or q14 and a model directory' >&2; exit 2 ;;
esac
if [[ ! -f "$id"_const25.pt ]]; then python origin25.py "$spec" collect; fi
if [[ "$id" == q38 ]]; then
    CAP=.4 python books21.py "$spec" fit eval
fi
CAP=.24 python count31.py "$spec"
if [[ "$id" == q14 ]]; then
    MAPBATCH=10 python sweep31.py "$spec" B85 B90 B95 B98 I85 I90 I95 I98 O85 O90
    MAPBATCH=6 python sweep31.py "$spec" O95 O98 V79 V85 V90 V98 V100 NF F B79 I79 O79
else
    python sweep31.py "$spec"
fi
case "$id" in
  mini|ll|q25|q38) MAPBATCH=7 python confirm31.py "$spec" ;;
esac
case "$id" in
  q25|ll) MAPBATCH=10 python rate31.py "$spec" ;;
esac
case "$id" in
  q25|mis|q38) CAP=.38 python needle31.py "$spec" 12 BF F B79 I79 B95 D64 ;;
esac
