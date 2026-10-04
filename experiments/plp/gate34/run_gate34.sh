#!/usr/bin/env bash
# Gate 3.4 protocol run -- one side (gpu | cpu), resumable (skips existing outputs).
#
# Protocol (spec 2026-10-03-stage3-experiment-spec.md, LOCKED):
#   gpu: V0  12 seeds 0..11, eps=0.3, theta=0.9, T=300s, order=volume
#        V2  10 seeds 0..9,  eps=0.3, theta=0,   T=120s, order=volume
#        V3  1 pass, order=input, first-fit, eps=0, theta=0.9
#        speedup: 3 reps x 15 instances, eps=0 single pass, wall incl. spawn
#   cpu: V1  12 seeds 0..11, eps=0.3, theta=0.9, T=300s (same as V0, X925-pinned)
#        speedup: same as gpu (also X925-pinned)
#
# usage: PIN_CORE=5 bash run_gate34.sh <gpu|cpu> [ROOT]
# Note 2026-10-04: shared_service LEFT RUNNING on Spark (user decision) -> GPU-side
# timings are under contention; see MANIFEST.md.

set -u
MODE=${1:-}
ROOT=${2:-$(cd "$(dirname "$0")/.." && pwd)}
[ -n "$MODE" ] || { echo "usage: $0 <gpu|cpu> [ROOT]"; exit 2; }

case "$MODE" in
  gpu) BIN=$ROOT/gpu/plp_gpu_cuda ;;
  cpu) BIN=$ROOT/gpu/plp_gpu ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
[ -x "$BIN" ] || { echo "binary not found: $BIN"; exit 2; }

OUT=$ROOT/gate34/results
LOGDIR=$ROOT/gate34/logs
LOG=$LOGDIR/${MODE}.log
mkdir -p "$OUT/V0" "$OUT/V1" "$OUT/V2" "$OUT/V3" \
         "$OUT/speedup_gpu" "$OUT/speedup_cpu" "$LOGDIR"

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

# RUNBIN: applies the X925 pin on cpu mode (single thread, big core), so every
# cpu-side measurement (V1 quality AND speedup passes) runs on the same core.
RUNBIN() {
  if [ "$MODE" = cpu ]; then
    taskset -c "${PIN_CORE:-5}" "$BIN" "$@"
  else
    "$BIN" "$@"
  fi
}

# run_one OUTFILE [instance-args...] -- skips if OUTFILE exists non-empty.
run_one() {
  local out=$1; shift
  if [ -s "$out" ]; then return 0; fi
  log "START $out"
  if RUNBIN "$@" --json > "$out" && [ -s "$out" ]; then
    log "DONE  $out"
  else
    log "FAIL  $out"
  fi
}

instances() { for i in $(seq 1 15); do echo "$ROOT/data/BR${i}_050.txt"; done; }

log "=== run_gate34 $MODE start (pid $$, pin ${PIN_CORE:-n/a}) ==="

for inst in $(instances); do
  name=$(basename "$inst" .txt)
  if [ "$MODE" = gpu ]; then
    for s in $(seq 0 11); do
      run_one "$OUT/V0/${name}_s${s}.json" "$inst" --seed "$s" --eps 0.3 --theta 0.9 --time 300
    done
    for s in $(seq 0 9); do
      run_one "$OUT/V2/${name}_s${s}.json" "$inst" --seed "$s" --eps 0.3 --theta 0 --time 120
    done
    run_one "$OUT/V3/${name}_s0.json" "$inst" --order input --first-fit --eps 0 --single-pass --theta 0.9
  else
    for s in $(seq 0 11); do
      run_one "$OUT/V1/${name}_s${s}.json" "$inst" --seed "$s" --eps 0.3 --theta 0.9 --time 300
    done
  fi
done

# speedup regime: fixed work (1 deterministic pass, eps=0), wall time
# INCLUDING process spawn, 3 reps (spec section 6.4)
SOUT=$OUT/speedup_${MODE}
for rep in 1 2 3; do
  for inst in $(instances); do
    name=$(basename "$inst" .txt)
    out=$SOUT/${name}_rep${rep}.json
    if [ -s "$out" ]; then continue; fi
    log "START $out"
    t0=$(date +%s.%N)
    RUNBIN "$inst" --eps 0 --single-pass --json > "$out"
    rc=$?
    t1=$(date +%s.%N)
    printf '%s rep=%s wall=%.3f rc=%s\n' "$name" "$rep" "$(echo "$t1 $t0" | awk '{print $1-$2}')" "$rc" >> "$SOUT/walls.txt"
    log "DONE  $out"
  done
done

log "=== run_gate34 $MODE finished ==="
