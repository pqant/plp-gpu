#!/usr/bin/env bash
# Auto-chain BR-A -> BR-B per side (Path A campaign). Server-side; survives
# session rotation. One instance per side:
#   REJIM_FROM=BR-A MU_FROM=0.25 REJIM_TO=BR-B MU_TO=0.28 SIDE=gpu nohup bash watch_binding.sh &
# Flow (side): wait for "run_binding <side> finished" in BR-A log -> integrity
# check (expected counts) -> if short, RESUME BR-A (idempotent, max 3 tries) ->
# when complete, launch BR-B for that side (nohup pattern). If integrity still
# short after 3 resumes: log FAIL and stop (never launch BR-B on bad BR-A).

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SIDE=${SIDE:?}
REJIM_FROM=${REJIM_FROM:-BR-A}; MU_FROM=${MU_FROM:-0.25}
REJIM_TO=${REJIM_TO:-BR-B};   MU_TO=${MU_TO:-0.28}
LOG=$ROOT/gate34/logs_binding/watcher_${SIDE}.log
mkdir -p "$ROOT/gate34/logs_binding"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

count() { ls "$ROOT/gate34/results_binding/$REJIM_FROM/$1" 2>/dev/null | grep -c '\.json$' || echo 0; }
nonempty_count() { find "$ROOT/gate34/results_binding/$REJIM_FROM/$1" -name '*.json' -size +1 2>/dev/null | wc -l; }

expected() {
  if [ "$SIDE" = gpu ]; then echo "B0:180 B1:150"; else echo "B2:180 B3:15"; fi
}

# 1) wait for BR-A finish on this side (10-min poll; also covers crashed script:
#    if no run_binding proc AND log unfinished AND no proc -> resume-fill below)
while true; do
  if grep -q "run_binding $SIDE finished" "$ROOT/gate34/logs_binding/${REJIM_FROM}_${SIDE}.log" 2>/dev/null; then
    log "BR-A finished marker seen on $SIDE"
    break
  fi
  if ! pgrep -f "run_binding.sh $SIDE" >/dev/null; then
    log "WARNING: run_binding $SIDE not running and no finish marker; will try resume-fill"
    break
  fi
  sleep 600
done

# 2) integrity + resume-fill (max 3 rounds)
for try in 1 2 3; do
  ok=1
  for spec in $(expected); do
    v=${spec%%:*}; want=${spec##*:}
    got=$(nonempty_count "$v")
    if [ "$got" -lt "$want" ]; then ok=0; log "integrity round $try: $v $got/$want (short)"; fi
  done
  [ "$ok" = 1 ] && break
  log "resume-filling BR-A $SIDE (attempt $try)"
  if [ "$SIDE" = gpu ]; then
    REGIME=$REJIM_FROM MU=$MU_FROM bash "$ROOT/gate34/run_binding.sh" gpu >> "$LOG" 2>&1
  else
    REGIME=$REJIM_FROM MU=$MU_FROM PIN_CORE=${PIN_CORE:-5} bash "$ROOT/gate34/run_binding.sh" cpu >> "$LOG" 2>&1
  fi
done

ok=1
for spec in $(expected); do
  v=${spec%%:*}; want=${spec##*:}
  got=$(nonempty_count "$v")
  [ "$got" -ge "$want" ] || { ok=0; log "FINAL INTEGRITY FAIL: $v $got/$want -- BR-B NOT launched"; }
done
[ "$ok" = 1 ] || exit 1

# 3) launch BR-B for this side
log "launching BR-B (MU=$MU_TO) on $SIDE"
if [ "$SIDE" = gpu ]; then
  (cd "$ROOT/gate34" && REGIME=$REJIM_TO MU=$MU_TO nohup bash run_binding.sh gpu \
     > logs_binding/nohup_${REJIM_TO}_gpu.out 2>&1 &)
else
  (cd "$ROOT/gate34" && REGIME=$REJIM_TO MU=$MU_TO PIN_CORE=${PIN_CORE:-5} nohup bash run_binding.sh cpu \
     > logs_binding/nohup_${REJIM_TO}_cpu.out 2>&1 &)
fi
sleep 5
log "BR-B $SIDE launched (see logs_binding/${REJIM_TO}_${SIDE}.log)"
