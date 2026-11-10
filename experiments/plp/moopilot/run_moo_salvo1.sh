#!/usr/bin/env bash
# SALVO 1 sub-1.5 floor probes (cp-209 plan, MOOPILOT_BRIEF.md). Mirror of
# run_moo_pilot.sh with ONE difference: the floor list comes from FLOORS
# instead of the fixed {1.5,1.7,1.9,tau} pilot grid. Engine stays frozen:
# same BIN + BINARY_MD5 lock, same CLI (--tlimit 600 --json --scoring
# fsr-band --emit-band 0.03 --emit-m1-floor <floor>); only floor varies.
# Plan: BR5 floors {1.4,1.3}, BR6 floors {1.4,1.3} (cheap probe first),
# BR7 {1.3} only if the pilot BR7 f1.5 wave closed no. Launch AFTER
# MOOPILOT_COMPLETE so the pilot pool=20 waves are not contaminated.
# Writes into the same results_moop/$cls/f$floor tree so the aggregator
# picks the rows up; separate LOG/LEDGER keep moop.log monitoring clean.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../plp-parity/moopilot
BIN="$ROOT/plp_stack"
MD5_FILE="$ROOT/BINARY_MD5"
CLASSES="${CLASSES:-BR5 BR6}"
FLOORS="${FLOORS:-1.4 1.3}"
POOL="${POOL:-20}"
COUNT="${COUNT:-20}"
TLIMIT="${TLIMIT:-600}"
PY="${PY:-python3}"
RESULTS="$ROOT/results_moop"
LOG="${LOG:-$ROOT/logs/moop_salvo.log}"
LEDGER="${LEDGER:-$ROOT/logs/moop_salvo_ledger.tsv}"
mkdir -p "$RESULTS" "$(dirname "$LOG")"

md5_cmd() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}';
  else md5 -q "$1"; fi
}
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_cmd "$BIN")"
W="$(cat "$MD5_FILE" 2>/dev/null || echo MISSING)"
if [ "$M" != "$W" ]; then log "ABORT md5 mismatch $M want $W"; exit 1; fi
log "md5 pre-lock OK $M (SALVO 1)"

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
    LIST="/tmp/moop_salvo_${cls}_${floor}_${COUNT}.list"
    : > "$LIST"
    for n in $(seq 1 "$COUNT"); do
      f="$ROOT/data/instances_full/$(printf '%s_%03d' "$cls" "$n").txt"
      [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
      echo "$f" >> "$LIST"
    done
    log "=== SALVO $cls floor=$floor start: $(wc -l < "$LIST") files (expect $COUNT) pool=$POOL tlimit=$TLIMIT scoring=fsr-band emit_band=0.03 ==="
    # shellcheck disable=SC2016
    xargs -P "$POOL" -I{} bash -c 'run_one "$1" "$2" "$3"' _ {} "$cls" "$floor" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
    DONE_CNT=$(find "$RESULTS/$cls/f$floor" -name '*.json' -size +1c | wc -l | tr -d ' ')
    log "=== SALVO $cls floor=$floor done: $DONE_CNT/$COUNT ==="
  done
done

M="$(md5_cmd "$BIN")"
if [ "$M" != "$W" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK - SALVO1_COMPLETE"
