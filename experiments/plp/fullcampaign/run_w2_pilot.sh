#!/usr/bin/env bash
# cp-162 Arm W mini-pilot (FSR_ADVANTAGE_BRIEF.md): lateral selection reward.
# BR1/BR2/BR3 instances 001-025, device-12 lockstep, pilot protocol (300 s,
# eps 0.3, theta 0.9, order volume, seed 0 + 12 rows) with --stab-w1 4
# --stab-diag --stab-w2 W2 on the md5-locked v3 binary. Resumable (skips
# existing non-empty files). Pre-registered gate: FSR_ADVANTAGE_BRIEF.md.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v3/plp_gpu_cuda_v3"
MD5_EXPECT="$(cat "$BASE/gpu_v3/md5.txt")"
TIME="${TIME:-300}"
POOL="${POOL:-16}"
W2V="${W2:-4}"
LOG="$BASE/logs/w2_pilot_w${W2V}.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

ls "$BASE"/instances/BR{1,2,3}_*.txt | grep -E '_0(0[1-9]|1[0-9]|2[0-5])\.txt$' > /tmp/pilot75_w2.list
N=$(wc -l < /tmp/pilot75_w2.list)
log "pilot set: $N files (expect 75)"
if [ "$N" != "75" ]; then log "ABORT pilot set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=w2
  local f="$1" dir="$2" w_="$3" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps 0.3 --theta 0.9 --order volume \
       --device 12 --stab-w1 4 --stab-diag --stab-w2 "$w_" \
       --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL device-mode $name w2=$w_ -> per-seed fallback"
  rm -f "$out"
  local s
  for s in $(seq 0 11); do
    local so="$dir/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps 0.3 --theta 0.9 --order volume \
      --stab-w1 4 --stab-diag --stab-w2 "$w_" --json > "$so" 2>>"$LOG" \
      || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

DIR="$BASE/results_w2/w4_w${W2V}"
mkdir -p "$DIR"
log "=== w2=$W2V start (pool=$POOL) ==="
# shellcheck disable=SC2016
xargs -a /tmp/pilot75_w2.list -P "$POOL" -I{} bash -c \
  'run_one "$1" "$2" "$3"' _ {} "$DIR" "$W2V" 2>>"$LOG" || log "xargs rc $?"
done_cnt=$(find "$DIR" -name '*.json' -size +1c | wc -l)
log "w2=$W2V done: $done_cnt result files under $DIR"

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- W2_PILOT_COMPLETE"
