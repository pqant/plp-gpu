#!/usr/bin/env bash
# cp-161 lock-off device regression: the v3 kernel with lock OFF must match
# the md5-locked v2 binary byte-for-byte on deterministic runs
# (single-pass, eps 0, no-theta) -- seeds {0,7,42} x {BR1_050, BR2_012},
# device-12. time_s is normalized (wall-clock field).
set -u
BASE="$HOME/$WORKSPACE/plp-full"
V2="$BASE/gpu_v2/plp_gpu_cuda_v2"
V3="$BASE/gpu_v3/plp_gpu_cuda_v3"
MD5_EXPECT="$(cat "$BASE/gpu_v3/md5.txt")"
LOG="$BASE/logs/lock_regression.log"

md5_now() { md5sum "$V3" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT v3 md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "v3 md5 OK $M"

fail=0
for inst in BR1_050 BR2_012; do
  f="$BASE/instances/$inst.txt"
  for s in 0 7 42; do
    a=$("$V2" "$f" --seed "$s" --single-pass --eps 0 --no-theta --device 12 --json 2>>"$LOG" | sed 's/"time_s": *[0-9.e+-]*/"time_s":0/g')
    b=$("$V3" "$f" --seed "$s" --single-pass --eps 0 --no-theta --device 12 --json 2>>"$LOG" | sed 's/"time_s": *[0-9.e+-]*/"time_s":0/g')
    if [ -n "$a" ] && [ "$a" = "$b" ]; then
      log "PASS $inst seed $s (device lock-off byte-identical)"
    else
      log "FAIL $inst seed $s"
      fail=1
    fi
  done
done
if [ "$fail" = 0 ]; then log "LOCK_REGRESSION_COMPLETE"; else log "LOCK_REGRESSION_FAILED"; fi
exit "$fail"
