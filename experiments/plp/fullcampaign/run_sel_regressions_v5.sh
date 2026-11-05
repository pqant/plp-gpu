#!/usr/bin/env bash
# cp-165 program H (SEL_BRIEF.md) pre-pilot regressions for the v5 binary.
# R1: v5 with metrics OFF (w1=w2=0, lock off, default band) must match the
#     md5-locked v2 byte-for-byte -- seeds {0,7,42} x {BR1_050, BR2_012}, 6/6.
# R2: v5 WITHOUT --stab-band at D1 flags (eps 0.1, w1 4, w2 4, diag) must
#     match md5-locked v4 byte-for-byte -- seeds {0,7,42} x BR1_050, 3/3.
# single-pass forces one device pass -> deterministic (parity protocol from
# run_lock_regression_v4.sh / run_lock_parity_v4.sh). Both must PASS before
# the pilot counts.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
V2="$BASE/gpu_v2/plp_gpu_cuda_v2"
V4="$BASE/gpu_v4/plp_gpu_cuda_v4"
V5="$BASE/gpu_v5/plp_gpu_cuda_v5"
LOG="$BASE/logs/sel_regressions_v5.log"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

norm() { sed 's/"time_s": *[0-9.e+-]*/"time_s":0/g'; }

M2F="$(cat "$BASE/gpu_v2/md5.txt")"; M4F="$(cat "$BASE/gpu_v4/md5.txt")"; M5F="$(cat "$BASE/gpu_v5/md5.txt")"
M2="$(md5sum "$V2" | awk '{print $1}')"; [ "$M2" = "$M2F" ] || { log "ABORT v2 md5 mismatch $M2"; exit 1; }
M4="$(md5sum "$V4" | awk '{print $1}')"; [ "$M4" = "$M4F" ] || { log "ABORT v4 md5 mismatch $M4"; exit 1; }
M5="$(md5sum "$V5" | awk '{print $1}')"; [ "$M5" = "$M5F" ] || { log "ABORT v5 md5 mismatch $M5"; exit 1; }
log "md5 pre-lock OK v2=$M2 v4=$M4 v5=$M5"

fail=0

# --- R1: v5 metrics-off == v2 (frozen D4' EXACT path) ---
for inst in BR1_050 BR2_012; do
  f="$BASE/instances/$inst.txt"
  for s in 0 7 42; do
    a=$("$V2" "$f" --seed "$s" --single-pass --eps 0 --no-theta --device 12 --json 2>>"$LOG" | norm)
    b=$("$V5" "$f" --seed "$s" --single-pass --eps 0 --no-theta --device 12 --json 2>>"$LOG" | norm)
    if [ -n "$a" ] && [ "$a" = "$b" ]; then
      log "R1 PASS $inst seed $s (v5 metrics-off byte-identical to v2)"
    else
      log "R1 FAIL $inst seed $s"
      fail=1
    fi
  done
done

# --- R2: v5 no-band at D1 flags == v4 ---
for s in 0 7 42; do
  f="$BASE/instances/BR1_050.txt"
  a=$("$V4" "$f" --seed "$s" --single-pass --eps 0.1 --theta 0.9 --order volume \
      --device 12 --stab-w1 4 --stab-diag --stab-w2 4 --json 2>>"$LOG" | norm)
  b=$("$V5" "$f" --seed "$s" --single-pass --eps 0.1 --theta 0.9 --order volume \
      --device 12 --stab-w1 4 --stab-diag --stab-w2 4 --json 2>>"$LOG" | norm)
  if [ -n "$a" ] && [ "$a" = "$b" ]; then
    log "R2 PASS BR1_050 seed $s (v5 no-band byte-identical to v4)"
  else
    log "R2 FAIL BR1_050 seed $s"
    fail=1
  fi
done

if [ "$fail" = 0 ]; then log "SEL_REGRESSIONS_COMPLETE"; else log "SEL_REGRESSIONS_FAILED"; fi
exit "$fail"
