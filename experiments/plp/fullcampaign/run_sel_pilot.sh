#!/usr/bin/env bash
# cp-165 program H selection-band pilot (SEL_BRIEF.md): hard volume-band
# guard + strong metric weights in host select_best, BR1 #001-025 (25
# instances), device-12 lockstep, 300 s, eps 0.1, md5-locked v5 binary.
# Arms run sequentially. Flags passed explicitly (no env-flag bleed).
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v5/plp_gpu_cuda_v5"
MD5_EXPECT="$(cat "$BASE/gpu_v5/md5.txt")"
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LOG="$BASE/logs/sel_pilot.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

: > /tmp/pilot25_sel.list
for n in $(seq -w 1 25); do
  f="$BASE/instances/BR1_0$n.txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> /tmp/pilot25_sel.list
done
N=$(wc -l < /tmp/pilot25_sel.list)
log "pilot set: $N files (expect 25)"
if [ "$N" != "25" ]; then log "ABORT pilot set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=w1 $4=w2 $5=band
  local f="$1" dir="$2" w1_="$3" w2_="$4" b_="$5" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps 0.1 --theta 0.9 --order volume \
       --device 12 --stab-w1 "$w1_" --stab-w2 "$w2_" --stab-band "$b_" --stab-diag \
       --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL device-mode $name arm -> per-seed fallback"
  rm -f "$out"
  local s
  for s in $(seq 0 11); do
    local so="$dir/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps 0.1 --theta 0.9 --order volume \
      --stab-w1 "$w1_" --stab-w2 "$w2_" --stab-band "$b_" --stab-diag \
      --json > "$so" 2>>"$LOG" || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

run_arm() { # $1=name $2=w1 $3=w2 $4=band
  local arm="$1" w1_="$2" w2_="$3" b_="$4"
  local dir="$BASE/results_sel/$arm"
  mkdir -p "$dir"
  log "=== sel arm $arm (w1=$w1_ w2=$w2_ band=$b_) start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a /tmp/pilot25_sel.list -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3" "$4" "$5"' _ {} "$dir" "$w1_" "$w2_" "$b_" 2>>"$LOG" || log "xargs rc $?"
  local done_cnt
  done_cnt=$(find "$dir" -name '*.json' -size +1c | wc -l)
  log "sel arm $arm done: $done_cnt result files under $dir"
}

run_arm S1_band_005_w4   4  200 0.005
run_arm S2_band_010_w4   4  200 0.010
run_arm S3_band_005_w40  40 200 0.005
run_arm S4_band_005_bal  40 40  0.005

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- SEL_PILOT_COMPLETE"
