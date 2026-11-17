#!/usr/bin/env bash
# SUPPLY 1 wave (Task 4-C, cp-214, MOOPILOT_BRIEF.md follow-up).
# Mirror of run_moo_archive1.sh with four differences: (1) results land in a
# separate results_supply tree under a variant-suffixed cell dir, (2) EXTRA
# carries additional frozen-CLI knobs this wave varies (default: --max-bl
# 8000), whose campaign defaults were never touched, (3) separate log/ledger
# + marker SUPPLY1_COMPLETE, (4) the ledger cell string carries the variant
# suffix so the aggregator can pull it as a distinct arm. Engine stays
# frozen: same BIN + BINARY_MD5 lock; every knob here is part of the frozen
# CLI surface, only the values differ from the campaign defaults.
# Why: ARCHIVE 1 exhausted the offline-selection lever - the maxvol oracle
# stayed below BGM on BR5/6/7 (90.494/89.841/88.740 vs 91.05/90.70/90.44)
# and each run produced only ~22-26 DISTINCT iteration packings while bl2
# pinned at the default --max-bl 2000 cap nearly everywhere (plp_stack.cpp
# 285-296: the cap was already known to bound 71/100 BR1 instances). BUDGET 1
# only doubled time at constant supply, so the block-supply hypothesis was
# never tested. This wave tests it (wider block list -> richer distinct pool
# -> higher oracle) before considering any md5-gated engine edit.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../plp-parity/moopilot
BIN="$ROOT/plp_stack"
MD5_FILE="$ROOT/BINARY_MD5"
CLASSES="${CLASSES:-BR5 BR6 BR7}"
FLOOR="${FLOOR:-1.3}"
ARCHIVE_K="${ARCHIVE_K:-500}"
POOL="${POOL:-20}"
COUNT="${COUNT:-20}"
TLIMIT="${TLIMIT:-600}"
PY="${PY:-python3}"
VARIANT="${VARIANT:-bl8000}"
EXTRA="${EXTRA:---max-bl 8000}"
RESULTS="$ROOT/results_supply"
LOG="${LOG:-$ROOT/logs/moop_supply.log}"
LEDGER="${LEDGER:-$ROOT/logs/moop_supply_ledger.tsv}"
mkdir -p "$RESULTS" "$(dirname "$LOG")"

md5_cmd() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}';
  else md5 -q "$1"; fi
}
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_cmd "$BIN")"
W="$(cat "$MD5_FILE" 2>/dev/null || echo MISSING)"
if [ "$M" != "$W" ]; then log "ABORT md5 mismatch $M want $W"; exit 1; fi
log "md5 pre-lock OK $M (SUPPLY 1 variant=$VARIANT extra=[$EXTRA])"

CELLSTR="f${FLOOR}-a${ARCHIVE_K}-${VARIANT}"
run_one() {   # $1 instance file, $2 class, $3 floor
  local f="$1" cls="$2" floor="$3" name dir out
  name="$(basename "$f" .txt)"
  dir="$RESULTS/$cls/f${floor}-a${ARCHIVE_K}-${VARIANT}"; out="$dir/$name.json"
  mkdir -p "$dir"
  if [ ! -s "$out" ]; then
    if ! "$BIN" "$f" --tlimit "$TLIMIT" --json --scoring fsr-band \
        --emit-band 0.03 --emit-m1-floor "$floor" --archive "$ARCHIVE_K" $EXTRA > "$out" 2>>"$LOG"; then
      log "FAIL $cls $CELLSTR $name (exit $?) - removing partial $out"
      rm -f "$out"
      return 1
    fi
  fi
  "$PY" "$ROOT/moo_line.py" "$f" "$out" "$cls" "$CELLSTR" "$name" "$LEDGER" 2>>"$LOG"
}
export BIN LOG LEDGER PY TLIMIT RESULTS ROOT ARCHIVE_K VARIANT EXTRA CELLSTR
export -f run_one log

for cls in $CLASSES; do
  LIST="/tmp/moop_supply_${cls}_${FLOOR}_k${ARCHIVE_K}_${VARIANT}_${COUNT}.list"
  : > "$LIST"
  for n in $(seq 1 "$COUNT"); do
    f="$ROOT/data/instances_full/$(printf '%s_%03d' "$cls" "$n").txt"
    [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
    echo "$f" >> "$LIST"
  done
  log "=== SUPPLY $cls floor=$FLOOR k=$ARCHIVE_K variant=$VARIANT extra=[$EXTRA] start: $(wc -l < "$LIST") files (expect $COUNT) pool=$POOL tlimit=$TLIMIT scoring=fsr-band emit_band=0.03 ==="
  # shellcheck disable=SC2016
  xargs -P "$POOL" -I{} bash -c 'run_one "$1" "$2" "$3"' _ {} "$cls" "$FLOOR" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
  DONE_CNT=$(find "$RESULTS/$cls/f$FLOOR-a$ARCHIVE_K-$VARIANT" -name '*.json' -size +1c | wc -l | tr -d ' ')
  log "=== SUPPLY $cls floor=$FLOOR k=$ARCHIVE_K variant=$VARIANT done: $DONE_CNT/$COUNT ==="
done

M="$(md5_cmd "$BIN")"
if [ "$M" != "$W" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK - SUPPLY1_COMPLETE"
