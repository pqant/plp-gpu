#!/usr/bin/env bash
# TABU 1 wave (Task 4-B third-edit rotation, cp-216, DIV_BRIEF.md).
# Mirror of run_moo_lns1.sh with THREE differences: (1) BIN is the separate
# plp_stack_tabu build (separate BINARY_MD5_TABU lock; the frozen plp_stack
# and BINARY_MD5 are never touched), (2) EXTRA carries the new TABU knobs
# --tabu-rounds/--tabu-tenure/--tabu-kmax/--tabu-seed + RCL with LNS OFF
# (single-variable isolation - see DIV_BRIEF.md third-edit section and the
# cp-216 scan record), (3) results land in results_tabu with the variant
# suffix + marker TABU1_COMPLETE.
# Why: LNS 1 verdict (measured): sel1.20 90.954/90.417/89.236 vs BGM
# 91.05/90.70/90.44 - closest miss yet but NO WIN, and sel1.20 == maxvol in
# all classes with M1 1.63-1.74 >> 1.20: the M1 constraint stopped binding,
# POOL QUALITY is the ceiling. The LNS block hill-climbs (destroy champion,
# accept only improvements); TABU descends instead (destroy current, accept
# unconditionally, tabu list with tenure blocks move reversals). BGM2003-
# spirited intensification per maintainer approval; expected: maxvol oracle
# crosses BGM, offline chooser already operates at its ceiling.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../plp-parity/moopilot
BIN="${BIN:-$ROOT/plp_stack_tabu}"
MD5_FILE="${MD5_FILE:-$ROOT/BINARY_MD5_TABU}"
CLASSES="${CLASSES:-BR5 BR6 BR7}"
FLOOR="${FLOOR:-1.3}"
ARCHIVE_K="${ARCHIVE_K:-500}"
POOL="${POOL:-20}"
COUNT="${COUNT:-20}"
TLIMIT="${TLIMIT:-600}"
PY="${PY:-python3}"
VARIANT="${VARIANT:-tabu1}"
EXTRA="${EXTRA:---tabu-rounds 3000 --tabu-tenure 7 --tabu-kmax 3 --tabu-seed 1 --rcl-seed 1 --rcl-theta 0.05}"
RESULTS="$ROOT/results_tabu"
LOG="${LOG:-$ROOT/logs/moop_tabu.log}"
LEDGER="${LEDGER:-$ROOT/logs/moop_tabu_ledger.tsv}"
mkdir -p "$RESULTS" "$(dirname "$LOG")"

md5_cmd() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}';
  else md5 -q "$1"; fi
}
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_cmd "$BIN")"
W="$(cat "$MD5_FILE" 2>/dev/null || echo MISSING)"
if [ "$M" != "$W" ]; then log "ABORT md5 mismatch $M want $W"; exit 1; fi
log "md5 pre-lock OK $M (TABU 1 variant=$VARIANT extra=[$EXTRA])"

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
  LIST="/tmp/moop_tabu_${cls}_${FLOOR}_k${ARCHIVE_K}_${VARIANT}_${COUNT}.list"
  : > "$LIST"
  for n in $(seq 1 "$COUNT"); do
    f="$ROOT/data/instances_full/$(printf '%s_%03d' "$cls" "$n").txt"
    [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
    echo "$f" >> "$LIST"
  done
  log "=== TABU $cls floor=$FLOOR k=$ARCHIVE_K variant=$VARIANT extra=[$EXTRA] start: $(wc -l < "$LIST") files (expect $COUNT) pool=$POOL tlimit=$TLIMIT scoring=fsr-band emit_band=0.03 ==="
  # shellcheck disable=SC2016
  xargs -P "$POOL" -I{} bash -c 'run_one "$1" "$2" "$3"' _ {} "$cls" "$FLOOR" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
  DONE_CNT=$(find "$RESULTS/$cls/f$FLOOR-a$ARCHIVE_K-$VARIANT" -name '*.json' -size +1c | wc -l | tr -d ' ')
  log "=== TABU $cls floor=$FLOOR k=$ARCHIVE_K variant=$VARIANT done: $DONE_CNT/$COUNT ==="
done

M="$(md5_cmd "$BIN")"
if [ "$M" != "$W" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK - TABU1_COMPLETE"
