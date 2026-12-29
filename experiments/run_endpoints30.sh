#!/usr/bin/env bash
# One checkpoint at a time. Run from an independent working copy after the earlier stages.
set -euo pipefail
cd "$(dirname "$0")"
id="$1"
spec="$1=$2"
export CAP=.48 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2
case "$id" in
    mini|old|mis|q25) methods=(post64 pre64 both64 repair only shift first front next) ;;
    ll|q38|q14) methods=(post64 pre64 both64 full clip repair only shift first front next) ;;
    *) echo "Use mini, old, mis, q25, ll, q38 or q14 with its local model directory" >&2; exit 2 ;;
esac
if [[ ! -f "$id"_const25.pt ]]; then python origin25.py "$spec" collect; fi
EVAL_BATCH=3 MAPBATCH=5 python paired30.py "$spec" text "${methods[@]}"
CAP=.24 python probe30.py "$spec"
CAP=.25 python odds30.py "$spec"
EVAL_BATCH=4 MAPBATCH=5 CAP=.25 python levels30.py "$spec" text
case "$id" in
    mis|q25|ll) EVAL_BATCH=4 MAPBATCH=6 CAP=.32 python prec30.py "$spec" text ;;
esac
if [[ "$id" == q25 ]]; then
    for j in 0 1; do
        CAP=.41 REPEAT30="$j" python long30.py "$spec" post64 pre64 both64 best_0 fit_0 front next jfree_0
        CAP=.27 REPEAT30="$j" python longgrid30.py "$spec"
    done
    CAP=.42 MAPBATCH=4 EVAL_BATCH=3 python task30.py "$spec" stream
    CAP=.39 MAPBATCH=4 EVAL_BATCH=3 python task30.py "$spec" pro10
    CAP=.18 python clock30.py "$spec"
fi
