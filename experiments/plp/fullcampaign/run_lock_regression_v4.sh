#!/usr/bin/env bash
# cp-162 Arm G v4 regression: the v4 kernel (with tau code present but lock
# OFF) must match the md5-locked v2 binary byte-for-byte on deterministic
# runs (single-pass, eps 0, no-theta) -- same protocol as
# run_lock_regression.sh. seeds {0,7,42} x {BR1_050, BR2_012}, device-12.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
V2="$BASE/gpu_v2/plp_gpu_cuda_v2"
V4="$BASE/gpu_v4/plp_gpu_cuda_v4"
MD5_EXPECT="$(cat "$BASE/gpu_v4/md5.txt")"
LOG="$BASE/logs/lock_regression_v4.log"

md5_now() { md5sum "$V4" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT v4 md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "v4 md5 OK $M"

fail=0
for inst in BR1_050 BR2_012; do
  f="$BASE/instances/$inst.txt"
  for s in 0 7 42; do
    a=$("$V2" "$f" --seed "$s" --single-pass --eps 0 --no-theta --device 12 --json 2>>"$LOG" | sed 's/"time_s": *[0-9.e+-]*/"time_s":0/g')
    b=$("$V4" "$f" --seed "$s" --single-pass --eps 0 --no-theta --device 12 --json 2>>"$LOG" | sed 's/"time_s": *[0-9.e+-]*/"time_s":0/g')
    if [ -n "$a" ] && [ "$a" = "$b" ]; then
      log "PASS $inst seed $s (v4 lock-off byte-identical to v2)"
    else
      log "FAIL $inst seed $s"
      fail=1
    fi
  done
done
if [ "$fail" = 0 ]; then log "V4_REGRESSION_COMPLETE"; else log "V4_REGRESSION_FAILED"; fi
exit "$fail"
