#!/usr/bin/env bash
# Binding-regime (Path A) campaign run -- one side (gpu | cpu), resumable.
# Pattern copied from gate34/run_gate34.sh (LOCKED original; NOT modified here).
# Protocol: gate34/PLAN_BINDING_REGIME.md (approved 2026-10-31, maintainer).
#
#   REGIME=BR-A MU=0.25 PIN_CORE=5 bash run_binding.sh <gpu|cpu>
#
#   gpu: B0  12 seeds 0..11, eps=0.3, theta=0.9, T=300s, --mu MU
#        B1  10 seeds 0..9,  eps=0.3, theta=0,   T=120s, --mu MU
#   cpu: B2  12 seeds 0..11, eps=0.3, theta=0.9, T=300s (X925-pinned)
#        B3  1 pass, order=input, first-fit, eps=0, theta=0.9, s0
#
# Outputs: results_binding/<REGIME>/<VARIANT>/<inst>_s<seed>.json
# Existing Gate 3.4 data (gate34/results/) is LOCKED -- never written here.
# shared_service stays resident on Spark (user decision 2026-10-04): wall-clock under
# contention only; placements are deterministic.

set -u
MODE=${1:-}
ROOT=${2:-$(cd "$(dirname "$0")/.." && pwd)}
REGIME=${REGIME:-}
MU=${MU:-}
[ -n "$MODE" ] || { echo "usage: REGIME=BR-A MU=0.25 $0 <gpu|cpu> [ROOT]"; exit 2; }
[ -n "$REGIME" ] || { echo "REGIME must be set (e.g. BR-A)"; exit 2; }
[ -n "$MU" ]    || { echo "MU must be set (e.g. 0.25)"; exit 2; }

case "$MODE" in
  gpu) BIN=$ROOT/gpu/plp_gpu_cuda ;;
  cpu) BIN=$ROOT/gpu/plp_gpu ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
[ -x "$BIN" ] || { echo "binary not found: $BIN"; exit 2; }

OUT=$ROOT/gate34/results_binding/$REGIME
LOGDIR=$ROOT/gate34/logs_binding
LOG=$LOGDIR/${REGIME}_${MODE}.log
mkdir -p "$OUT/B0" "$OUT/B1" "$OUT/B2" "$OUT/B3" "$LOGDIR"

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

RUNBIN() {
  if [ "$MODE" = cpu ]; then
    taskset -c "${PIN_CORE:-5}" "$BIN" "$@"
  else
    "$BIN" "$@"
  fi
}

run_one() {
  local out=$1; shift
  if [ -s "$out" ]; then return 0; fi
  log "START $out"
  if RUNBIN "$@" --json > "$out" && [ -s "$out" ]; then
    log "DONE  $out"
  else
    log "FAIL  $out"
    rm -f "$out"
  fi
}

instances() { for i in $(seq 1 15); do echo "$ROOT/data/BR${i}_050.txt"; done; }

log "=== run_binding $MODE start (pid $$, pin ${PIN_CORE:-n/a}, REGIME=$REGIME MU=$MU) ==="

for inst in $(instances); do
  name=$(basename "$inst" .txt)
  if [ "$MODE" = gpu ]; then
    for s in $(seq 0 11); do
      run_one "$OUT/B0/${name}_s${s}.json" "$inst" --seed "$s" --eps 0.3 --theta 0.9 --time 300 --mu "$MU"
    done
    for s in $(seq 0 9); do
      run_one "$OUT/B1/${name}_s${s}.json" "$inst" --seed "$s" --eps 0.3 --theta 0 --time 120 --mu "$MU"
    done
  else
    for s in $(seq 0 11); do
      run_one "$OUT/B2/${name}_s${s}.json" "$inst" --seed "$s" --eps 0.3 --theta 0.9 --time 300 --mu "$MU"
    done
    run_one "$OUT/B3/${name}_s0.json" "$inst" --order input --first-fit --eps 0 --single-pass --theta 0.9 --mu "$MU"
  fi
done

log "=== run_binding $MODE finished (REGIME=$REGIME) ==="
echo "run_binding $MODE finished (REGIME=$REGIME)"
