#!/usr/bin/env bash
# SALVO 2 sub-1.3 floor probes (cp-212, MOOPILOT_BRIEF.md follow-up).
# Mirror of run_moo_salvo1.sh: engine stays frozen (same BIN + BINARY_MD5
# lock, same CLI); only the floor list varies. SALVO 1 proved the floor
# lever plateaus at 1.3/1.4 while mean M1 (1.64-1.86) keeps a wide margin
# above the 1.14 WIN gate, so the sub-1.3 region was never probed.
# Plan: BR5/BR6/BR7 floors {1.2, 1.1}, BR5 first (closest gap -0.56).
# Writes into the same results_moop/$cls/f$floor tree so the aggregator
# auto-discovers the rows; separate LOG/LEDGER keep moop.log monitoring
# clean. Resume-safe: non-empty JSON skipped.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../plp-parity/moopilot
BIN="$ROOT/plp_stack"
MD5_FILE="$ROOT/BINARY_MD5"
CLASSES="${CLASSES:-BR5 BR6 BR7}"
FLOORS="${FLOORS:-1.2 1.1}"
POOL="${POOL:-20}"
COUNT="${COUNT:-20}"
TLIMIT="${TLIMIT:-600}"
MARKER="${MARKER:-SALVO2_COMPLETE}"
PY="${PY:-python3}"
RESULTS="$ROOT/results_moop"
LOG="${LOG:-$ROOT/logs/moop_salvo2.log}"
LEDGER="${LEDGER:-$ROOT/logs/moop_salvo2_ledger.tsv}"
mkdir -p "$RESULTS" "$(dirname "$LOG")"

md5_cmd() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}';
  else md5 -q "$1"; fi
}
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_cmd "$BIN")"
W="$(cat "$MD5_FILE" 2>/dev/null || echo MISSING)"
if [ "$M" != "$W" ]; then log "ABORT md5 mismatch $M want $W"; exit 1; fi
log "md5 pre-lock OK $M (SALVO 2)"

run_one() {   # $1 instance file, $2 class, $3 floor
  local f="$1" cls="$2" floor="$3" name dir out
  name="$(basename "$f" .txt)"
  dir="$RESULTS/$cls/f$floor"; out="$dir/$name.json"
  mkdir -p "$dir"
  if [ ! -s "$out" ]; then
    if ! "$BIN" "$f" --tlimit "$TLIMIT" --json --scoring fsr-band \
        --emit-band 0.03 --emit-m1-floor "$floor" > "$out" 2>>"$LOG"; then
      log "FAIL $cls f$floor $name (exit $?) - removing partial $out"
      rm -f "$out"
      return 1
    fi
  fi
  "$PY" "$ROOT/moo_line.py" "$f" "$out" "$cls" "$floor" "$name" "$LEDGER" 2>>"$LOG"
}
export BIN LOG LEDGER PY TLIMIT RESULTS ROOT
export -f run_one log

for cls in $CLASSES; do
  for floor in $FLOORS; do
    LIST="/tmp/moop_salvo2_${cls}_${floor}_${COUNT}.list"
    : > "$LIST"
    for n in $(seq 1 "$COUNT"); do
      f="$ROOT/data/instances_full/$(printf '%s_%03d' "$cls" "$n").txt"
      [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
      echo "$f" >> "$LIST"
    done
    log "=== SALVO2 $cls floor=$floor start: $(wc -l < "$LIST") files (expect $COUNT) pool=$POOL tlimit=$TLIMIT scoring=fsr-band emit_band=0.03 ==="
    # shellcheck disable=SC2016
    xargs -P "$POOL" -I{} bash -c 'run_one "$1" "$2" "$3"' _ {} "$cls" "$floor" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
    DONE_CNT=$(find "$RESULTS/$cls/f$floor" -name '*.json' -size +1c | wc -l | tr -d ' ')
    log "=== SALVO2 $cls floor=$floor done: $DONE_CNT/$COUNT ==="
  done
done

M="$(md5_cmd "$BIN")"
if [ "$M" != "$W" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK - $MARKER"
