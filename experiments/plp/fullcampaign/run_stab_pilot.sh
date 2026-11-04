#!/usr/bin/env bash
# cp-159 stability-reward pilot: BR1/BR2/BR3 instances 001-025, device-12
# lockstep, full campaign protocol (300 s, eps 0.3, theta 0.9, order volume,
# seed 0 + 12 rows). One output dir per w1 value. Resumable (skips existing
# non-empty files). md5 pre/post lock on the v2 binary.
#
# Pre-registered bar: see STABILITY_REWARD_BRIEF.md (pilot PASS gate + full
# campaign bar were fixed BEFORE any reward-on run).
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v2/plp_gpu_cuda_v2"
MD5_EXPECT="$(cat "$BASE/gpu_v2/md5.txt")"
TIME="${TIME:-300}"
POOL="${POOL:-16}"
W1_LIST="${W1_LIST:-2 1 4}"
LOG="$BASE/logs/stab_pilot.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

# Pilot set: classes 1-3, instances 001-025 (75 files).
ls "$BASE"/instances/BR{1,2,3}_*.txt | grep -E '_0(0[1-9]|1[0-9]|2[0-5])\.txt$' > /tmp/pilot75.list
N=$(wc -l < /tmp/pilot75.list)
log "pilot set: $N files (expect 75)"
if [ "$N" != "75" ]; then log "ABORT pilot set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=w1
  local f="$1" dir="$2" w="$3" name out s
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps 0.3 --theta 0.9 --order volume \
       --device 12 --stab-w1 "$w" --stab-diag --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL device-mode $name w=$w -> per-seed fallback"
  rm -f "$out"
  for s in $(seq 0 11); do
    local so="$dir/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps 0.3 --theta 0.9 --order volume \
      --stab-w1 "$w" --stab-diag --json > "$so" 2>>"$LOG" \
      || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

for w in $W1_LIST; do
  DIR="$BASE/results_stab/w$w"
  mkdir -p "$DIR"
  log "=== w1=$w start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a /tmp/pilot75.list -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3"' _ {} "$DIR" "$w" 2>>"$LOG" || log "xargs rc $?"
  done_cnt=$(find "$DIR" -name '*.json' -size +1c | wc -l)
  log "w1=$w done: $done_cnt result files under $DIR"
done

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- STAB_PILOT_COMPLETE"
