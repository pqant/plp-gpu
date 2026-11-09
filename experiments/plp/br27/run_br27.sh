#!/usr/bin/env bash
# BR2-7 stack campaign runner (cp-201, BR27_BRIEF.md). Mirror of the
# committed champion runner run_go2_p2.sh: frozen CLI --tlimit 600 --json
# --scoring fsr-band --emit-band 0.03, source pinned at 936f2d4, md5
# pre+post lock (BINARY_MD5 file written at build), resume-safe (non-empty
# JSON skipped). Designed for the Spark mirror
# ($WORKSPACE/plp-parity/br27) with POOL=20 (maintainer
# decision 2026-11-09) but runs anywhere (macOS/Linux md5/md5sum).
# Per completion br27_line.py appends one ledger line to logs/br27_ledger.tsv.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../plp-parity/br27
BIN="$ROOT/plp_stack"
MD5_FILE="$ROOT/BINARY_MD5"
CLASSES="${CLASSES:-BR2 BR3 BR4 BR5 BR6 BR7}"
POOL="${POOL:-20}"
COUNT="${COUNT:-100}"
TLIMIT="${TLIMIT:-600}"
PY="${PY:-python3}"
RESULTS="$ROOT/results_br27"
LOG="${LOG:-$ROOT/logs/br27.log}"
LEDGER="${LEDGER:-$ROOT/logs/br27_ledger.tsv}"
mkdir -p "$RESULTS" "$(dirname "$LOG")"

md5_cmd() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}';
  else md5 -q "$1"; fi
}
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_cmd "$BIN")"
W="$(cat "$MD5_FILE" 2>/dev/null || echo MISSING)"
if [ "$M" != "$W" ]; then log "ABORT md5 mismatch $M want $W"; exit 1; fi
log "md5 pre-lock OK $M"

run_one() {   # $1 instance file, $2 class
  local f="$1" cls="$2" name dir out
  name="$(basename "$f" .txt)"
  dir="$RESULTS/$cls"; out="$dir/$name.json"
  mkdir -p "$dir"
  if [ ! -s "$out" ]; then
    if ! "$BIN" "$f" --tlimit "$TLIMIT" --json --scoring fsr-band \
        --emit-band 0.03 > "$out" 2>>"$LOG"; then
      log "FAIL $name (exit $?) - removing partial $out"
      rm -f "$out"
      return 1
    fi
  fi
  "$PY" "$ROOT/br27_line.py" "$f" "$out" "$cls" "$name" "$LEDGER" 2>>"$LOG"
}
export BIN LOG LEDGER PY TLIMIT RESULTS ROOT
export -f run_one log

for cls in $CLASSES; do
  LIST="/tmp/br27_${cls}_${COUNT}.list"
  : > "$LIST"
  for n in $(seq 1 "$COUNT"); do
    f="$ROOT/data/instances_full/$(printf '%s_%03d' "$cls" "$n").txt"
    [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
    echo "$f" >> "$LIST"
  done
  log "=== $cls start: $(wc -l < "$LIST") files (expect $COUNT) pool=$POOL tlimit=$TLIMIT scoring=fsr-band emit_band=0.03 ==="
  # shellcheck disable=SC2016
  xargs -P "$POOL" -I{} bash -c 'run_one "$1" "$2"' _ {} "$cls" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
  DONE_CNT=$(find "$RESULTS/$cls" -name '*.json' -size +1c | wc -l | tr -d ' ')
  log "=== $cls done: $DONE_CNT/$COUNT ==="
done

M="$(md5_cmd "$BIN")"
if [ "$M" != "$W" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK - BR27_COMPLETE"
