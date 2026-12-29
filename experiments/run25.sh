#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag="$1"
spec="$1=$2"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 BATCH=2 EVAL_BATCH=4 STREAMS=64 CAP=.26 MAPBATCH=2
case "$tag" in
    mini|old)
        python origin25.py "$spec" both ref raw center pre preC bias preB other step cstep int mx
        if [[ "$tag" == mini ]]; then python origin25.py "$spec" text rot; fi
        if [[ "$tag" == mini ]]; then
            python mid25.py "$spec"
            CAP=.48 python speed25.py "$spec" 1 8192
            CAP=.48 python speed25.py "$spec" 4 8192
        fi
        ;;
    q38) python origin25.py "$spec" both ref raw center pre preC step cstep int mx ;;
    mis|ll) python origin25.py "$spec" both preC step cstep int mx ;;
    q25)
        python origin25.py "$spec" both bias other preC preB rot step cstep int mx
        python mid25.py "$spec"
        python origin25.py "$spec" stream bias preB
        python origin25.py "$spec" pro10 bias preB
        python dstream25.py "$spec" stream pro10
        python babi25.py "$spec" 8 32 ref mse16 fit16 tr hom bias preB
        python babi25.py "$spec" 16 16 ref mse16 fit16 tr hom bias preB
        python dlong25.py "$spec" 8
        python dlong25.py "$spec" 16
        ;;
    *) echo 'Expected q25, mini, old, mis, ll or q38' >&2; exit 1 ;;
esac
