#!/usr/bin/env bash
# cp-171 program M Phase 1: LNS postpass (v7) on BR1 (CLIMB_BRIEF.md).
# Byte-identical to the committed L1 command (run_climb0.sh) EXCEPT
# --order volume (L1 default) and the added --lns-iter 8 postpass. v7
# md5-locked binary, device-12 lockstep + committed per-seed fallback,
# 300 s cap, pool 16. Flags passed explicitly (no env-flag bleed).
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v7/plp_gpu_cuda_v7"
MD5_EXPECT="$(cat "$BASE/gpu_v7/md5.txt")"
MD5_WANT=e746d2887a14a3a6b92cdfd86bdaaa80
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LNS_ITER="${LNS_ITER:-8}"
LOG="$BASE/logs/climb1.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ] || [ "$M" != "$MD5_WANT" ]; then
  log "ABORT md5 mismatch $M (file $MD5_EXPECT want $MD5_WANT)"; exit 1
fi
log "md5 pre-lock OK $M"

run_one() { # $1=file $2=dir $3=guide_rows $4=band $5=w1 $6=w2
  local f="$1" dir="$2" gr_="$3" b_="$4" w1_="$5" w2_="$6" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps 0.1 --theta 0.9 --order volume \
       --device 12 --stab-w1 "$w1_" --stab-w2 "$w2_" --stab-band "$b_" --stab-diag \
       --lock-s 1 --lock-l 1 --guide-rows "$gr_" --guide-scope eps \
       --lns-iter "$LNS_ITER" --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  echo "$(date '+F %T') FAIL device-mode $name arm -> per-seed fallback" >> "$LOG"
  rm -f "$out"
  local s
  for s in $(seq 0 11); do
    local so="$dir/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps 0.1 --theta 0.9 --order volume \
      --stab-w1 "$w1_" --stab-w2 "$w2_" --stab-band "$b_" --stab-diag \
      --lock-s 1 --lock-l 1 --guide-rows "$gr_" --guide-scope eps \
      --lns-iter "$LNS_ITER" --json > "$so" 2>>"$LOG" \
      || echo "$(date '+F %T') FAIL fallback $name seed $s" >> "$LOG"
  done
}
export BIN TIME LOG LNS_ITER
export -f run_one

run_arm() { # $1=name $2=list_file $3=guide_rows $4=band $5=w1 $6=w2
  local arm="$1" list="$2" gr_="$3" b_="$4" w1_="$5" w2_="$6"
  local dir="$BASE/results_guide/$arm"
  mkdir -p "$dir"
  log "=== CLIMB1 arm $arm (order=volume rows=$gr_ band=$b_ w1=$w1_ w2=$w2_ lns=$LNS_ITER) start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a "$list" -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3" "$4" "$5" "$6"' _ {} "$dir" "$gr_" "$b_" "$w1_" "$w2_" 2>>"$LOG" || log "xargs rc $?"
  local done_cnt
  done_cnt=$(find "$dir" -name '*.json' -size +1c | wc -l)
  log "CLIMB1 arm $arm done: $done_cnt result files under $dir"
}

LIST="/tmp/climb1_BR1.list"
: > "$LIST"
for n in $(seq -w 1 100); do
  f="$BASE/instances/BR1_$n.txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> "$LIST"
done
N=$(wc -l < "$LIST")
log "BR1 set: $N files (expect 100)"
if [ "$N" != "100" ]; then log "ABORT BR1 set wrong size"; exit 1; fi
run_arm "M1_lns8" "$LIST" 8 0.015 160 200

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- CLIMB1_COMPLETE"
