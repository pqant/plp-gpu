#!/usr/bin/env bash
# cp-162 Arm G tau=1 parity: the v4 binary with lock (1,1) and DEFAULT tau
# must match the frozen v3b lock-on outputs byte-for-byte (FSR_ADVANTAGE_BRIEF
# Arm G sanity). single-pass forces exactly one device pass -> deterministic;
# eps 0.3 keeps the eps-random branch alive so the device roulette (the
# tau-dependent path) actually executes. seeds {0,7,42} x BR1_050, device-12.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
V3="$BASE/gpu_v3/plp_gpu_cuda_v3"
V4="$BASE/gpu_v4/plp_gpu_cuda_v4"
MD5_V3="$(cat "$BASE/gpu_v3/md5.txt")"
MD5_V4="$(cat "$BASE/gpu_v4/md5.txt")"
LOG="$BASE/logs/lock_parity_v4.log"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M3="$(md5sum "$V3" | awk '{print $1}')"
[ "$M3" = "$MD5_V3" ] || { log "ABORT v3 md5 mismatch $M3"; exit 1; }
M4="$(md5sum "$V4" | awk '{print $1}')"
[ "$M4" = "$MD5_V4" ] || { log "ABORT v4 md5 mismatch $M4"; exit 1; }
log "md5 pre-lock OK v3=$M3 v4=$M4"

fail=0
for s in 0 7 42; do
  f="$BASE/instances/BR1_050.txt"
  a=$("$V3" "$f" --seed "$s" --single-pass --eps 0.3 --theta 0.9 --order volume \
      --device 12 --stab-w1 4 --stab-diag --lock-s 1 --lock-l 1 --json 2>>"$LOG" \
      | sed 's/"time_s": *[0-9.e+-]*/"time_s":0/g')
  b=$("$V4" "$f" --seed "$s" --single-pass --eps 0.3 --theta 0.9 --order volume \
      --device 12 --stab-w1 4 --stab-diag --lock-s 1 --lock-l 1 --json 2>>"$LOG" \
      | sed 's/"time_s": *[0-9.e+-]*/"time_s":0/g')
  if [ -n "$a" ] && [ "$a" = "$b" ]; then
    log "PASS BR1_050 seed $s (v4 tau-default lock(1,1) byte-identical to v3b lock-on)"
  else
    log "FAIL BR1_050 seed $s"
    fail=1
  fi
done
if [ "$fail" = 0 ]; then log "V4_TAU_PARITY_COMPLETE"; else log "V4_TAU_PARITY_FAILED"; fi
exit "$fail"
