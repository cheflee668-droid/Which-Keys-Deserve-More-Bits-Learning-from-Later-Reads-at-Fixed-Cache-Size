#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in mini|q25|mis|ll|q38|q32) ;; *) exit 2 ;; esac
spec="$1=$2"
export CAP="${CAP:-.90}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 TOKENIZERS_PARALLELISM=false BATCH=2 EVAL_BATCH=2 MAPBATCH=12
mkdir -p measure43
if [[ -e measure43/"$1"_curves43.npz ]];then
    echo "Choose a fresh working copy without published measurements in measure43." >&2
    exit 1
fi
run() { python -u "$1"43.py "$spec"; }
run cal
if [[ "$1" == q32 ]];then run route; else run score; fi
case "$1" in
    ll|mis)
        if [[ ! -s pro10_sample.csv ]]; then cp results/pro10_sample.csv pro10_sample.csv; fi
        run choice
        run bench
        if [[ "$1" == mis ]];then export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; run resident;fi ;;
    mini)
        run small
        run runtime ;;
esac
