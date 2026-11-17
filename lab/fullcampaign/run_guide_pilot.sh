#!/usr/bin/env bash
# cp-166 program I PATH-A guided-rows pilot (PATHA_BRIEF.md): frozen/guided
# K-row split with pick-phase argmax guidance, BR1 #001-025 (25 instances),
# device-12 lockstep, 300 s, eps 0.1, md5-locked v6 binary. Selection fixed
# at the S1 config (w1 4, w2 200) + hard band + lock-s 1 lock-l 1; only the
# guidance knob (rows/scope) and band vary. Arms run sequentially. Flags
# passed explicitly (no env-flag bleed).
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v6/plp_gpu_cuda_v6"
MD5_EXPECT="$(cat "$BASE/gpu_v6/md5.txt")"
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LOG="$BASE/logs/guide_pilot.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

: > /tmp/pilot25_guide.list
for n in $(seq -w 1 25); do
  f="$BASE/instances/BR1_0$n.txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> /tmp/pilot25_guide.list
done
N=$(wc -l < /tmp/pilot25_guide.list)
log "pilot set: $N files (expect 25)"
if [ "$N" != "25" ]; then log "ABORT pilot set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=guide_rows $4=guide_scope $5=band
  local f="$1" dir="$2" gr_="$3" gs_="$4" b_="$5" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps 0.1 --theta 0.9 --order volume \
       --device 12 --stab-w1 4 --stab-w2 200 --stab-band "$b_" --stab-diag \
       --lock-s 1 --lock-l 1 --guide-rows "$gr_" --guide-scope "$gs_" \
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
      --stab-w1 4 --stab-w2 200 --stab-band "$b_" --stab-diag \
      --lock-s 1 --lock-l 1 --guide-rows "$gr_" --guide-scope "$gs_" \
      --json > "$so" 2>>"$LOG" || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

run_arm() { # $1=name $2=guide_rows $3=guide_scope $4=band
  local arm="$1" gr_="$2" gs_="$3" b_="$4"
  local dir="$BASE/results_guide/$arm"
  mkdir -p "$dir"
  log "=== guide arm $arm (rows=$gr_ scope=$gs_ band=$b_) start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a /tmp/pilot25_guide.list -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3" "$4" "$5"' _ {} "$dir" "$gr_" "$gs_" "$b_" 2>>"$LOG" || log "xargs rc $?"
  local done_cnt
  done_cnt=$(find "$dir" -name '*.json' -size +1c | wc -l)
  log "guide arm $arm done: $done_cnt result files under $dir"
}

run_arm G1_rows4_eps_b005  4 eps 0.005
run_arm G2_rows4_all_b005  4 all 0.005
run_arm G3_rows8_eps_b005  8 eps 0.005
run_arm G4_rows4_eps_b010  4 eps 0.010

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- GUIDE_PILOT_COMPLETE"
