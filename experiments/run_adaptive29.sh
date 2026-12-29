#!/usr/bin/env bash
# Use in a working copy containing the prepared inputs and calibrated maps.
set -euo pipefail
cd "$(dirname "$0")"
id="$1"
spec="$1=$2"
export CAP=.30 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 STREAMS=64 EVAL_BATCH=4 MAPBATCH=5
case "$id" in
    mini|old|mis|q25) ;;
    *) echo "Use mini, old, mis or q25 and a local model directory" >&2; exit 2 ;;
esac
if [[ ! -f "$id"_const25.pt ]]; then python origin25.py "$spec" collect; fi
main=(risk_32 end_32 mse_32 gain_32 free_0 edfree_0 best_0)
other=(risk_3 end_3 mse_3 gain_3 direct_3 endpoint_3 risk_8 end_8 mse_8 gain_8)
joint=(joint_32 jfree_0 joint_3 joint_8)
if [[ "$id" == q25 ]]; then main+=(direct_32 endpoint_32); fi
EVAL_BATCH=3 MAPBATCH=4 python adaptive29.py "$spec" text "${main[@]}"
if [[ "$id" == mini ]]; then
    EVAL_BATCH=2 python adaptive29.py "$spec" text "${other[@]}" direct_32 endpoint_32
else
    joint+=("${other[@]}")
fi
TITLE29=grid29 python adaptive29.py "$spec" text "${joint[@]}"
mb=5
if [[ "$id" == mis || "$id" == old ]]; then mb=4; fi
TITLE29=fix29 MAPBATCH="$mb" python adaptive29.py "$spec" text fixed_0 shrink_0 fit_0 shrink_32 sorted_32 fit_32
python scope29.py "$spec"
if [[ "$id" == mini || "$id" == old ]]; then
    REST=4 EVAL_BATCH=3 python base29.py "$spec"
fi
if [[ "$id" == q25 ]]; then
    python local29.py "$spec"
    for ds in stream pro10; do
        python adaptive29.py "$spec" "$ds" risk_32 end_32 mse_32 gain_32 free_0
        TITLE29=read29 python adaptive29.py "$spec" "$ds" joint_32 jfree_0 best_0
    done
    GROUP29=cmp python long29.py "$spec" def64 risk_32 end_32 mse_32 gain_32 free_0 best_0
    GROUP29=extra python long29.py "$spec" joint_32 jfree_0 risk_8 mse_8 end_8 joint_8
    GROUP29=width python long29.py "$spec" fixed_0 shrink_0 fit_0 shrink_32 sorted_32 fit_32
    GROUP29=rep python held29.py "$spec" def64 pro preB mse_32 end_32 gain_32 risk_32 joint_32
    python timed29.py "$spec"
fi
