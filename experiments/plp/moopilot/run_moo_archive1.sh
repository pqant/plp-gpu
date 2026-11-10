#!/usr/bin/env bash
# ARCHIVE 1 wave (Task 4-A, cp-212, MOOPILOT_BRIEF.md follow-up).
# Mirror of run_moo_salvo2.sh with THREE differences: (1) floor fixed at
# 1.3 (the per-class best from SALVO 1), (2) the frozen GO4 knob
# --archive 500 is added so every mode-2 run also dumps its DISTINCT
# validated candidate packings (cands[]: v/m1/m2/reward/placements, each
# already re-checked by the frozen predicate), and (3) results land in a
# separate results_archive tree. Engine stays frozen: same BIN +
# BINARY_MD5 lock; --archive defaults off and changes no other code path.
# Purpose: offline per-instance re-selection (aggregate_moo_archive.py)
# picks the max-volume candidate with m1 >= per-instance floor - the
# structural move the budget wave pointed to (search saturates before
# tlimit; the floor is not binding; the online band may pin a suboptimal
# champion while higher-volume lower-m1 candidates were seen).
# Queue: chain after SALVO 2 (single-serialize rule, no pool contention).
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
RESULTS="$ROOT/results_archive"
LOG="${LOG:-$ROOT/logs/moop_archive.log}"
LEDGER="${LEDGER:-$ROOT/logs/moop_archive_ledger.tsv}"
mkdir -p "$RESULTS" "$(dirname "$LOG")"

md5_cmd() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}';
  else md5 -q "$1"; fi
}
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_cmd "$BIN")"
W="$(cat "$MD5_FILE" 2>/dev/null || echo MISSING)"
if [ "$M" != "$W" ]; then log "ABORT md5 mismatch $M want $W"; exit 1; fi
log "md5 pre-lock OK $M (ARCHIVE 1)"

run_one() {   # $1 instance file, $2 class, $3 floor
  local f="$1" cls="$2" floor="$3" name dir out
  name="$(basename "$f" .txt)"
  dir="$RESULTS/$cls/f$floor-a$ARCHIVE_K"; out="$dir/$name.json"
  mkdir -p "$dir"
  if [ ! -s "$out" ]; then
    if ! "$BIN" "$f" --tlimit "$TLIMIT" --json --scoring fsr-band \
        --emit-band 0.03 --emit-m1-floor "$floor" --archive "$ARCHIVE_K" > "$out" 2>>"$LOG"; then
      log "FAIL $cls f$floor-a$ARCHIVE_K $name (exit $?) - removing partial $out"
      rm -f "$out"
      return 1
    fi
  fi
  "$PY" "$ROOT/moo_line.py" "$f" "$out" "$cls" "$floor-a$ARCHIVE_K" "$name" "$LEDGER" 2>>"$LOG"
}
export BIN LOG LEDGER PY TLIMIT RESULTS ROOT ARCHIVE_K
export -f run_one log

for cls in $CLASSES; do
  LIST="/tmp/moop_archive_${cls}_${FLOOR}_k${ARCHIVE_K}_${COUNT}.list"
  : > "$LIST"
  for n in $(seq 1 "$COUNT"); do
    f="$ROOT/data/instances_full/$(printf '%s_%03d' "$cls" "$n").txt"
    [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
    echo "$f" >> "$LIST"
  done
  log "=== ARCHIVE $cls floor=$FLOOR k=$ARCHIVE_K start: $(wc -l < "$LIST") files (expect $COUNT) pool=$POOL tlimit=$TLIMIT scoring=fsr-band emit_band=0.03 ==="
  # shellcheck disable=SC2016
  xargs -P "$POOL" -I{} bash -c 'run_one "$1" "$2" "$3"' _ {} "$cls" "$FLOOR" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
  DONE_CNT=$(find "$RESULTS/$cls/f$FLOOR-a$ARCHIVE_K" -name '*.json' -size +1c | wc -l | tr -d ' ')
  log "=== ARCHIVE $cls floor=$FLOOR k=$ARCHIVE_K done: $DONE_CNT/$COUNT ==="
done

M="$(md5_cmd "$BIN")"
if [ "$M" != "$W" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK - ARCHIVE1_COMPLETE"
