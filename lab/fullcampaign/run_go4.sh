#!/usr/bin/env bash
# cp-178 program GO4 archive-and-select pilot/campaign (GO4_BRIEF.md): the
# stack engine (plp_stack) on BR1 with OUR FSR scoring (fsr-band) and
# the in-run candidate archive (--archive K). maintainer mandate: "try other
# methods until we win" -- the win row is fill >= 94.51 & m1 >= 2.02 &
# m2 <= 8.50 & C3 == 0 (reported if reached); campaign PASS gate: mean fill
# >= 92.5 AND mean m1 >= 2.02 AND mean m2 <= 8.50 AND C3 == 0 over the
# selected union fallback rows (select_go4.py applies the frozen rule).
#
# FROZEN config (GO4_BRIEF scope lock -- no knob changes after numbers are
# seen): --scoring fsr-band --max-bl 8000 --emit-band 0.03 --archive 64
# --tlimit 600; guidance band is the binary default 0.015; no emit floor
# (the dual floors are applied by the post-hoc chooser, never by emission).
#
# Pilot: COUNT=10 DIR=results_guide/GO4_pilot. Campaign: defaults (COUNT=100,
# DIR=results_guide/GO4_campaign). Pool 10, md5 pre+post lock, resume-safe
# (non-empty JSON skipped), detached nohup at launch (cp-175 protection).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"        # experiments/plp
BIN="$ROOT/stack/plp_stack"
MD5_WANT=12a917d0a3675e6033197c717516be02      # GO4 build: --archive K (defaults byte-identical to GO3 ad9e30f1)
MAX_BL=8000                                     # frozen (supply side)
EMIT_BAND=0.03                                  # frozen (emission band)
ARCHIVE=64                                      # frozen (Pareto archive size, prune at 512 distinct)
TLIMIT="${TLIMIT:-600}"                         # registered per-instance cap
POOL="${POOL:-10}"
COUNT="${COUNT:-100}"
DIR="${DIR:-$ROOT/fullcampaign/results_guide/GO4_campaign}"
LOG="${LOG:-$ROOT/fullcampaign/logs/go4.log}"
mkdir -p "$DIR" "$(dirname "$LOG")"

md5_now() { md5 -q "$BIN"; }
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 mismatch $M want $MD5_WANT"; exit 1; fi
log "md5 pre-lock OK $M"

run_one() {
  local f="$1" dir="$2" out name
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --tlimit "$TLIMIT" --json --scoring fsr-band \
       --max-bl "$MAX_BL" --emit-band "$EMIT_BAND" --archive "$ARCHIVE" \
       > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL $name (exit $?) -- removing partial $out"
  rm -f "$out"
}
export BIN LOG TLIMIT MAX_BL EMIT_BAND ARCHIVE
export -f run_one log

LIST="/tmp/go4_BR1_${COUNT}.list"
: > "$LIST"
for n in $(seq 1 "$COUNT"); do
  f="$ROOT/data/instances_full/$(printf 'BR1_%03d' "$n").txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> "$LIST"
done
N=$(wc -l < "$LIST" | tr -d ' ')
log "GO4 set: $N files (expect $COUNT)"
if [ "$N" != "$COUNT" ]; then log "ABORT GO4 set wrong size"; exit 1; fi

log "=== GO4 start (frozen fsr-band max_bl=$MAX_BL emit_band=$EMIT_BAND archive=$ARCHIVE tlimit=$TLIMIT pool=$POOL count=$COUNT dir=$DIR) ==="
# shellcheck disable=SC2016
xargs -P "$POOL" -I{} bash -c \
  'run_one "$1" "$2"' _ {} "$DIR" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
DONE_CNT=$(find "$DIR" -name '*.json' -size +1c | wc -l | tr -d ' ')
log "GO4 done: $DONE_CNT result files under $DIR"

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- GO4_COMPLETE"
