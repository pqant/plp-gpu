#!/usr/bin/env bash
# One block-proof run: run_one.sh <BR-inst> <seed>. Resumable (existing
# non-empty JSON is skipped) -- same convention as gate34/run_gate34.sh.
# Knobs (env): TIME THETA EPS AMAX BMAX KMAX TOPK RESULTS.
set -u
inst=$1
seed=$2
out="${RESULTS:-results}/${inst}_s${seed}.json"
if [ -s "$out" ]; then exit 0; fi
if ./plp_block "../data/instances/${inst}.txt" --seed "$seed" \
     --time "${TIME:-300}" --eps "${EPS:-0.3}" --theta "${THETA:-0.9}" \
     --amax "${AMAX:-3}" --bmax "${BMAX:-3}" --kmax "${KMAX:-4}" \
     --topk "${TOPK:-8}" \
     --json > "$out.tmp" 2>> logs/run.log; then
    mv "$out.tmp" "$out"
    echo "DONE $inst s$seed" >> logs/run.log
else
    echo "FAIL $inst s$seed" >> logs/run.log
    rm -f "$out.tmp"
fi
