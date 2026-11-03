#!/usr/bin/env bash
# cp-147 block-proof campaign (see BRIEF.md): BR1-3 x seed 0..11, V0 protocol
# (eps .3, theta .9, 300 s). Quick scan example:
#   SEEDS="0 1 2" TIME=60 AMAX=4 BMAX=4 KMAX=6 EPS=0.5 bash run_blockproof.sh
set -euo pipefail
cd "$(dirname "$0")"
TIME=${TIME:-300}
THETA=${THETA:-0.9}
EPS=${EPS:-0.3}
AMAX=${AMAX:-3}
BMAX=${BMAX:-3}
KMAX=${KMAX:-4}
TOPK=${TOPK:-8}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9 10 11"}
PAR=${PAR:-12}
INSTS=${INSTS:-"BR1_050 BR2_050 BR3_050"}
mkdir -p "${RESULTS:-results}" logs
for inst in $INSTS; do
    for s in $SEEDS; do
        echo "$inst $s"
    done
done | xargs -n 2 -P "$PAR" ./run_one.sh
echo "ALL DONE (TIME=$TIME EPS=$EPS AMAX=$AMAX BMAX=$BMAX KMAX=$KMAX TOPK=$TOPK THETA=$THETA SEEDS='$SEEDS' PAR=$PAR)"
