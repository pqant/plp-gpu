#!/usr/bin/env bash
# Epsilon-constraint floor pilot runner (cp-204, MOOPILOT_BRIEF.md). Mirror
# of run_br27.sh (cp-201) with ONE added lever: --emit-m1-floor per cell.
# Grid: BR1..BR7 x floors {1.5, 1.7, 1.9, tau_HBal(class)} x first 20
# instances (same *_001..020 files BR27 ran for BR2-7, paired baseline;
# BR1 added by maintainer request cp-204, tau 2.02). Frozen BR27
# CLI otherwise: --tlimit 600 --json --scoring fsr-band --emit-band 0.03.
# Engine is the BR27-pinned binary; md5 pre+post lock against BINARY_MD5.
# Resume-safe (non-empty JSON skipped). Per completion moo_line.py appends
# one ledger line to logs/moop_ledger.tsv.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../plp-parity/moopilot
BIN="$ROOT/plp_stack"
MD5_FILE="$ROOT/BINARY_MD5"
CLASSES="${CLASSES:-BR1 BR2 BR3 BR4 BR5 BR6 BR7}"
POOL="${POOL:-20}"
COUNT="${COUNT:-20}"
TLIMIT="${TLIMIT:-600}"
PY="${PY:-python3}"
RESULTS="$ROOT/results_moop"
LOG="${LOG:-$ROOT/logs/moop.log}"
LEDGER="${LEDGER:-$ROOT/logs/moop_ledger.tsv}"
mkdir -p "$RESULTS" "$(dirname "$LOG")"

# Class-matched published HBal M1 (Ramos 2015 Tables 2.7/2.8,
# pb_class_table.json); tau floor per MOOPILOT_BRIEF.md.
tau_for() {
  case "$1" in
    BR1) echo 2.02 ;;
    BR2) echo 2.22 ;; BR3) echo 2.20 ;; BR4) echo 2.10 ;;
    BR5) echo 2.09 ;; BR6) echo 2.04 ;; BR7) echo 1.92 ;;
    *) echo "" ;;
  esac
}

md5_cmd() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}';
  else md5 -q "$1"; fi
}
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_cmd "$BIN")"
W="$(cat "$MD5_FILE" 2>/dev/null || echo MISSING)"
if [ "$M" != "$W" ]; then log "ABORT md5 mismatch $M want $W"; exit 1; fi
log "md5 pre-lock OK $M"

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
  T="$(tau_for "$cls")"
  [ -n "$T" ] || { log "ABORT unknown class $cls"; exit 1; }
  for floor in 1.5 1.7 1.9 "$T"; do
    LIST="/tmp/moop_${cls}_${floor}_${COUNT}.list"
    : > "$LIST"
    for n in $(seq 1 "$COUNT"); do
      f="$ROOT/data/instances_full/$(printf '%s_%03d' "$cls" "$n").txt"
      [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
      echo "$f" >> "$LIST"
    done
    log "=== $cls floor=$floor start: $(wc -l < "$LIST") files (expect $COUNT) pool=$POOL tlimit=$TLIMIT scoring=fsr-band emit_band=0.03 ==="
    # shellcheck disable=SC2016
    xargs -P "$POOL" -I{} bash -c 'run_one "$1" "$2" "$3"' _ {} "$cls" "$floor" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
    DONE_CNT=$(find "$RESULTS/$cls/f$floor" -name '*.json' -size +1c | wc -l | tr -d ' ')
    log "=== $cls floor=$floor done: $DONE_CNT/$COUNT ==="
  done
done

M="$(md5_cmd "$BIN")"
if [ "$M" != "$W" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK - MOOPILOT_COMPLETE"
