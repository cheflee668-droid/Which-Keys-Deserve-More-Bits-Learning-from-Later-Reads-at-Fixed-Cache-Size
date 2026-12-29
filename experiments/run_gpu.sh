#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag="${1:?checkpoint tag}"
spec="$tag=${2:?local path}"
: "${DEFECT_ROOT:?local DEFECT checkout}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 BATCH=2 EVAL_BATCH=4 STREAMS=16 REST=4 CAP="${CAP:-.265}"
cp results/pro10_sample.csv ./pro10_sample.csv
case "$tag" in
mis|q25) export MAPBATCH=3 ;;
ll|q14) export MAPBATCH=4 ;;
*) echo 'Use mis, q25, ll or q14' >&2 ; exit 1 ;;
esac
python model21.py "$spec"
python parts21.py "$spec"
python packed21.py "$tag"
if [[ "$tag" == ll || "$tag" == q14 ]]; then
    python replay21.py "$spec" text base fit16 mse16 end16 ref konly vonly one two fit4 fitmix16 fit1 split rank gain fitmix4
else
    python replay21.py "$spec" text base fit16 mse16 end16 konly vonly ref one two split fit4 fitmix16 fit1 rank gain fitmix4
fi
python replay21.py "$spec" stream games fit16 mse16 end16 fitmix16 ref fit4
MAPBATCH=3 python replay21.py "$spec" pro10 answers fit16 mse16 end16
if [[ "$tag" == mis || "$tag" == q25 ]]; then
    STREAMS=48 MAPBATCH=2 python extend21.py "$spec"
fi
MAPBATCH=2 python cross21.py "$spec" short
MAPBATCH=2 python cross21.py "$spec" long
MAPBATCH=4 python layers21.py "$spec"
python books21.py "$spec" fit
python books21.py "$spec" eval

# Precision and origin interventions. The first phase may also be reused on its own.
export MAPBATCH=2
python extra24.py "$spec"
python center24.py "$spec" collect
python controls24.py "$spec" pro10 native24 ref
python latency24.py "$spec"
case "$tag" in
mis|ll)
    python controls24.py "$spec" text ctrl24 tr tr5 rr pre
    ;;
q14)
    python controls24.py "$spec" text ctrl24 axisK axisV tr tr5 rr pre
    STREAMS=16 python controls24.py "$spec" stream axes24 axes
    ;;
q25)
    python controls24.py "$spec" text ctrl24 e5 rescue tr tr5 rr pre wide half32 splitK splitV
    ;;
esac
if [[ "$tag" == mis || "$tag" == q25 ]]; then
    python rest24.py "$spec"
fi
if [[ "$tag" == q25 ]]; then
    python controls24.py "$spec" text more24 more clip ols best5 plus
    python center24.py "$spec" text center hom new
    python repair24.py "$spec"
    STREAMS=16 python center24.py "$spec" stream hom new
    python follow24.py "$spec"
    STREAMS=64 python controls24.py "$spec" stream rawtr24 tr
    python center24.py "$spec" pro10 tr hom center new
    python needle24.py "$spec" 16384 16 ref fit16 mse16 tr
    python needlecenter24.py "$spec" 16384 16 hom
    python fuse24.py "$spec"
    python fast24.py "$spec"
else
    python controls24.py "$spec" text more24 more clip ols
    python center24.py "$spec" text center hom
fi
