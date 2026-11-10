#!/usr/bin/env bash
# BUDGET 1 diagnosis wave (Task 3, cp-212, MOOPILOT_BRIEF.md follow-up).
# Mirror of run_moo_salvo1.sh with TWO differences: (1) TLIMIT defaults to
# 1200 instead of 600 - the question is whether the hard-class fill gap vs
# BGM2003 is caused by search-budget truncation (bl1=2000 cap observed in
# the pilot/SALVO logs), and (2) results land in a SEPARATE results_budget
# tree so the pilot results_moop tree and the frozen aggregator rows stay
# untouched. Engine stays frozen: same BIN + BINARY_MD5 lock, same CLI
# (--json --scoring fsr-band --emit-band 0.03 --emit-m1-floor <floor>);
# only tlimit varies. Plan: BR5 floor 1.3 paired vs the completed 600 s
# cell. Separate LOG/LEDGER keep moop.log monitoring clean. Resume-safe:
# non-empty JSON skipped.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../plp-parity/moopilot
BIN="$ROOT/plp_stack"
MD5_FILE="$ROOT/BINARY_MD5"
CLASSES="${CLASSES:-BR5}"
FLOORS="${FLOORS:-1.3}"
POOL="${POOL:-20}"
COUNT="${COUNT:-20}"
TLIMIT="${TLIMIT:-1200}"
PY="${PY:-python3}"
RESULTS="$ROOT/results_budget"
LOG="${LOG:-$ROOT/logs/moop_budget.log}"
LEDGER="${LEDGER:-$ROOT/logs/moop_budget_ledger.tsv}"
mkdir -p "$RESULTS" "$(dirname "$LOG")"

md5_cmd() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}';
  else md5 -q "$1"; fi
}
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_cmd "$BIN")"
W="$(cat "$MD5_FILE" 2>/dev/null || echo MISSING)"
if [ "$M" != "$W" ]; then log "ABORT md5 mismatch $M want $W"; exit 1; fi
log "md5 pre-lock OK $M (BUDGET 1)"

run_one() {   # $1 instance file, $2 class, $3 floor
  local f="$1" cls="$2" floor="$3" name dir out
  name="$(basename "$f" .txt)"
  dir="$RESULTS/$cls/f$floor-t$TLIMIT"; out="$dir/$name.json"
  mkdir -p "$dir"
  if [ ! -s "$out" ]; then
    if ! "$BIN" "$f" --tlimit "$TLIMIT" --json --scoring fsr-band \
        --emit-band 0.03 --emit-m1-floor "$floor" > "$out" 2>>"$LOG"; then
      log "FAIL $cls f$floor-t$TLIMIT $name (exit $?) - removing partial $out"
      rm -f "$out"
      return 1
    fi
  fi
  "$PY" "$ROOT/moo_line.py" "$f" "$out" "$cls" "$floor-t$TLIMIT" "$name" "$LEDGER" 2>>"$LOG"
}
export BIN LOG LEDGER PY TLIMIT RESULTS ROOT
export -f run_one log

for cls in $CLASSES; do
  for floor in $FLOORS; do
    LIST="/tmp/moop_budget_${cls}_${floor}_t${TLIMIT}_${COUNT}.list"
    : > "$LIST"
    for n in $(seq 1 "$COUNT"); do
      f="$ROOT/data/instances_full/$(printf '%s_%03d' "$cls" "$n").txt"
      [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
      echo "$f" >> "$LIST"
    done
    log "=== BUDGET $cls floor=$floor tlimit=$TLIMIT start: $(wc -l < "$LIST") files (expect $COUNT) pool=$POOL scoring=fsr-band emit_band=0.03 ==="
    # shellcheck disable=SC2016
    xargs -P "$POOL" -I{} bash -c 'run_one "$1" "$2" "$3"' _ {} "$cls" "$floor" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
    DONE_CNT=$(find "$RESULTS/$cls/f$floor-t$TLIMIT" -name '*.json' -size +1c | wc -l | tr -d ' ')
    log "=== BUDGET $cls floor=$floor tlimit=$TLIMIT done: $DONE_CNT/$COUNT ==="
  done
done

M="$(md5_cmd "$BIN")"
if [ "$M" != "$W" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK - BUDGET1_COMPLETE"
