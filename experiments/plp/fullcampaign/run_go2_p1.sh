#!/usr/bin/env bash
# cp-174 program GO2 P1 full-fidelity campaign: stack engine
# (plp_stack) on BR1_001..100 (GO2_BRIEF.md). Pure fidelity: scoring OFF, default engine
# flags (--max-bl 2000 --min-fr 98 --min-ns 3 --stage-split 1:2) plus the
# pre-registered --tlimit 600 per-instance cap. Pool 10, md5 pre+post lock,
# resume-safe (non-empty JSON skipped).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"        # experiments/plp
BIN="$ROOT/stack/plp_stack"
MD5_WANT=564beb9377e6b5692b01b93b270e271e      # build after PCTRS best_first fix
TLIMIT="${TLIMIT:-600}"
POOL="${POOL:-10}"
DIR="$ROOT/fullcampaign/results_guide/GO2_p1"
LOG="$ROOT/fullcampaign/logs/go2_p1.log"
mkdir -p "$DIR" "$(dirname "$LOG")"

md5_now() { md5 -q "$BIN"; }
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 mismatch $M want $MD5_WANT"; exit 1; fi
log "md5 pre-lock OK $M"

run_one() {
  local f="$1" dir="$2" tlim="$3" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --tlimit "$tlim" --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL $name (exit $?) -- removing partial $out"
  rm -f "$out"
}
export BIN LOG
export -f run_one log

LIST="/tmp/go2_p1_BR1.list"
: > "$LIST"
for n in $(seq 1 100); do
  f="$ROOT/data/instances_full/$(printf 'BR1_%03d' "$n").txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> "$LIST"
done
N=$(wc -l < "$LIST" | tr -d ' ')
log "GO2_p1 set: $N files (expect 100)"
if [ "$N" != "100" ]; then log "ABORT GO2_p1 set wrong size"; exit 1; fi

log "=== GO2 P1 pilot start (tlimit=$TLIMIT pool=$POOL dir=$DIR) ==="
# shellcheck disable=SC2016
xargs -P "$POOL" -I{} bash -c \
  'run_one "$1" "$2" "$3"' _ {} "$DIR" "$TLIMIT" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
DONE_CNT=$(find "$DIR" -name '*.json' -size +1c | wc -l | tr -d ' ')
log "GO2 P1 done: $DONE_CNT result files under $DIR"

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- GO2_P1_COMPLETE"
