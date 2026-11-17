#!/usr/bin/env bash
# Path A follow-up micro-probe (maintainer approval 2026-11-02 ~22:20).
# Mirrors run_binding.sh (LOCKED, unmodified) -- writes ONLY to new data root results_probe/.
# Q1 (Yol 2): is theta=0.9 ever crossed at high mu on score-favorite instances (BR3,BR4,BR5)?
# Q2 (Yol 3 smoke): high-mu score distribution (engagement curve re-derivable offline).
# b3scan: B3-style single-pass first-fit (global max score arm, 0.8049) pushed to mu=0.90, all 15 instances.
#
# Usage:
#   SIDE=gpu MU=0.45            bash probe_mu.sh full     # B0 config stream (GPU)
#   SIDE=cpu MU=0.45 PIN_CORE=5 bash probe_mu.sh full     # B2 config stream (CPU-pinned)
#   SIDE=cpu PIN_CORE=7         bash probe_mu.sh b3scan   # single-pass scan (mu 0.45/0.60/0.90)
set -u
MODE=${1:-}
ROOT=${2:-$(cd "$(dirname "$0")/.." && pwd)}
SIDE=${SIDE:-}
MU=${MU:-}
PIN_CORE=${PIN_CORE:-5}
[ -n "$MODE" ] || { echo "usage: SIDE= MU= bash probe_mu.sh <full|b3scan>"; exit 2; }
case "$SIDE" in
  gpu) BIN=$ROOT/gpu/plp_gpu_cuda ;;
  cpu) BIN=$ROOT/gpu/plp_gpu ;;
  *) echo "unknown SIDE $SIDE"; exit 2 ;;
esac
[ -x "$BIN" ] || { echo "binary not found: $BIN"; exit 2; }

LOGDIR=$ROOT/gate34/logs_probe
PROBE=$ROOT/gate34/results_probe
mkdir -p "$LOGDIR" "$PROBE"
MUTAG=$(echo "$MU" | tr -d .)
TAG=${MODE}_${SIDE}_mu${MUTAG:-all}
LOG=$LOGDIR/$TAG.log
log() { echo "$(date +%FT%T) $*" >> "$LOG"; }

RUNBIN() {
  if [ "$SIDE" = cpu ]; then taskset -c "$PIN_CORE" "$BIN" "$@"; else "$BIN" "$@"; fi
}
run_one() {
  local out=$1; shift
  if [ -s "$out" ]; then return 0; fi
  log "START $out"
  if RUNBIN "$@" --json > "$out" && [ -s "$out" ]; then log "DONE  $out"; else log "FAIL  $out"; rm -f "$out"; fi
}

log "=== probe $TAG start (pid $$, pin $PIN_CORE) ==="
if [ "$MODE" = full ]; then
  [ -n "$MU" ] || { echo "MU required for full"; exit 2; }
  VAR=B0; if [ "$SIDE" = cpu ]; then VAR=B2; fi
  OUT=$PROBE/${SIDE}_mu${MUTAG}/$VAR
  mkdir -p "$OUT"
  for n in 3 4 5; do
    inst=$ROOT/data/BR${n}_050.txt
    for s in 0 1 2; do
      run_one "$OUT/BR${n}_050_s${s}.json" "$inst" --seed "$s" --eps 0.3 --theta 0.9 --time 300 --mu "$MU"
    done
  done
elif [ "$MODE" = b3scan ]; then
  OUT=$PROBE/b3scan
  mkdir -p "$OUT"
  for m in 0.45 0.60 0.90; do
    d=$OUT/mu$(echo "$m" | tr -d .)
    mkdir -p "$d"
    for i in $(seq 1 15); do
      inst=$ROOT/data/BR${i}_050.txt
      run_one "$d/BR${i}_050_s0.json" "$inst" --order input --first-fit --eps 0 --single-pass --theta 0.9 --mu "$m"
    done
  done
else
  echo "unknown MODE $MODE"; exit 2
fi
log "=== probe $TAG finished ==="
echo "probe $TAG finished"
