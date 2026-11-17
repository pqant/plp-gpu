#!/usr/bin/env bash
# cp-161 search-side interlock mini-pilot: BR1/BR2/BR3 instances 001-025,
# device-12 lockstep, full campaign protocol (300 s, eps 0.3, theta 0.9,
# order volume, seed 0 + 12 rows) with --stab-w1 4 --stab-diag and the v2
# roulette guidance --lock-s/--lock-l. Resumable (skips existing non-empty
# files). md5 pre/post lock on the v3 binary.
#
# Pre-registered bar: INTERLOCK_BRIEF.md (PASS gate mean m1_pool_max > 2.3;
# fill guard < 79.5 -> retune (2,1) once). Baseline = results_stab/w4 (lock
# off, same protocol). LOCK_S/LOCK_L default 1/1 (pre-registered arm);
# LOCK_S=2 LOCK_L=1 only after a fill-guard failure.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
# cp-162 Arm G: BIN_DIR/TAU overrides (defaults reproduce the frozen v3b run).
BIN_DIR="${BIN_DIR:-$BASE/gpu_v3}"
BIN="${BIN:-$BIN_DIR/plp_gpu_cuda_v3}"
MD5_EXPECT="$(cat "$BIN_DIR/md5.txt")"
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LS="${LOCK_S:-1}"
LL="${LOCK_L:-1}"
TAU="${TAU:-1}"
TAUSUF=""; [ "$TAU" != "1" ] && TAUSUF="_tau${TAU}"
LOG="$BASE/logs/lock_pilot_s${LS}_l${LL}${TAUSUF}.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

# Pilot set: classes 1-3, instances 001-025 (75 files).
ls "$BASE"/instances/BR{1,2,3}_*.txt | grep -E '_0(0[1-9]|1[0-9]|2[0-5])\.txt$' > /tmp/pilot75_lock.list
N=$(wc -l < /tmp/pilot75_lock.list)
log "pilot set: $N files (expect 75)"
if [ "$N" != "75" ]; then log "ABORT pilot set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=ls $4=ll $5=tau
  local f="$1" dir="$2" s_="$3" l_="$4" t_="$5" name out extra=""
  [ "$t_" != "1" ] && extra="--lock-tau $t_"
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps 0.3 --theta 0.9 --order volume \
       --device 12 --stab-w1 4 --stab-diag --lock-s "$s_" --lock-l "$l_" \
       $extra --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL device-mode $name lock($s_,$l_) tau=$t_ -> per-seed fallback"
  rm -f "$out"
  local s
  for s in $(seq 0 11); do
    local so="$dir/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps 0.3 --theta 0.9 --order volume \
      --stab-w1 4 --stab-diag --lock-s "$s_" --lock-l "$l_" $extra \
      --json > "$so" 2>>"$LOG" \
      || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

DIR="$BASE/results_lock/w4_s${LS}_l${LL}${TAUSUF}"
mkdir -p "$DIR"
log "=== lock($LS,$LL) tau=$TAU start (pool=$POOL) ==="
# shellcheck disable=SC2016
xargs -a /tmp/pilot75_lock.list -P "$POOL" -I{} bash -c \
  'run_one "$1" "$2" "$3" "$4" "$5"' _ {} "$DIR" "$LS" "$LL" "$TAU" 2>>"$LOG" || log "xargs rc $?"
done_cnt=$(find "$DIR" -name '*.json' -size +1c | wc -l)
log "lock($LS,$LL) done: $done_cnt result files under $DIR"

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- LOCK_PILOT_COMPLETE"
