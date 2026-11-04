#!/usr/bin/env bash
# cp-160 time-scaling probe: 10 BR1-3 instances, 900 s (3x pilot budget),
# device-12 lockstep, w1=4 + --stab-diag. Questions whether the m1_pool_max
# ceiling (~2.0 at 300 s) grows with ~3x passes. Pre-registered gate:
# TIMEPROBE_BRIEF.md. Resumable; md5 pre/post lock on the v2 binary.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v2/plp_gpu_cuda_v2"
MD5_EXPECT="$(cat "$BASE/gpu_v2/md5.txt")"
TIME="${TIME:-900}"
POOL="${POOL:-10}"
W1="${W1:-4}"
DIR="$BASE/results_probe/w4_t900"
LOG="$BASE/logs/timeprobe.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

# Probe set: deterministic 10 files spread over BR1/BR2/BR3.
LIST=/tmp/probe10.list
: > "$LIST"
for n in BR1_001 BR1_005 BR1_010 BR1_015 BR2_002 BR2_007 BR2_012 BR3_003 BR3_008 BR3_013; do
  f="$BASE/instances/$n.txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> "$LIST"
done
N=$(wc -l < "$LIST")
log "probe set: $N files (expect 10)"
if [ "$N" != "10" ]; then log "ABORT probe set wrong size"; exit 1; fi

run_one() { # $1=file
  local f="$1" name out s
  name="$(basename "$f" .txt)"
  out="$DIR/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps 0.3 --theta 0.9 --order volume \
       --device 12 --stab-w1 "$W1" --stab-diag --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL device-mode $name -> per-seed fallback"
  rm -f "$out"
  for s in $(seq 0 11); do
    local so="$DIR/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps 0.3 --theta 0.9 --order volume \
      --stab-w1 "$W1" --stab-diag --json > "$so" 2>>"$LOG" \
      || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG DIR W1
export -f run_one

mkdir -p "$DIR"
log "=== probe t=${TIME}s start (pool=$POOL, w1=$W1) ==="
# shellcheck disable=SC2016
xargs -a "$LIST" -P "$POOL" -I{} bash -c 'run_one "$1"' _ {} 2>>"$LOG" || log "xargs rc $?"
done_cnt=$(find "$DIR" -name '*.json' -size +1c | wc -l)
log "probe done: $done_cnt result files under $DIR"

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- TIMEPROBE_COMPLETE"
