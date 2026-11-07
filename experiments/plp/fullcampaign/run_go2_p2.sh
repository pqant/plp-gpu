#!/usr/bin/env bash
# cp-175 program GO2 P2 stability-aware pilot/campaign: stack engine
# (plp_stack) on BR1 with OUR FSR scoring ON (GO2_BRIEF.md P2 gate: mean
# fill >= 90.0 AND mean m1 >= 2.02 AND C3 == 0). Default engine flags
# (--max-bl 2000 --min-fr 98 --min-ns 3 --stage-split 1:2) plus the
# pre-registered --tlimit 600 per-instance cap and --scoring <variant>.
# P2-SWEEP (cp-176): EMIT_BAND env adds --emit-band F (champion-emission
# band only; guidance band stays frozen at the registered 0.015).
# GO3 (cp-177, GO3_BRIEF.md): MAX_BL env (--max-bl, default 2000 = prior
# behaviour), GUID_BAND env (--band F; --emit-band afterwards still wins for
# the emission band), EMIT_M1_FLOOR env (--emit-m1-floor F, constrained
# emission 0 = off). Pilot: COUNT=10 DIR=<pilot dir>. Campaign: defaults (COUNT=100, DIR=GO2_p2).
# Pool 10, md5 pre+post lock, resume-safe (non-empty JSON skipped).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"        # experiments/plp
BIN="$ROOT/stack/plp_stack"
MD5_WANT=ad9e30f1fbdef9b3c9de5ee503e30b89      # build with GO3 (--emit-m1-floor constrained emission; defaults byte-identical to P2-SWEEP)
SCORING="${SCORING:?SCORING required: fsr|fsr-band}"
EMIT_BAND="${EMIT_BAND:-}"                      # "" = binary default (both bands 0.015)
MAX_BL="${MAX_BL:-2000}"                        # GO3: block-list cap (8000 in the GO3 bundle)
GUID_BAND="${GUID_BAND:-}"                      # GO3: "" = binary default 0.015 guidance band
EMIT_M1_FLOOR="${EMIT_M1_FLOOR:-}"              # GO3: "" = off; 2.02 = constrained emission
TLIMIT="${TLIMIT:-600}"
POOL="${POOL:-10}"
COUNT="${COUNT:-100}"
DIR="${DIR:-$ROOT/fullcampaign/results_guide/GO2_p2}"
LOG="${LOG:-$ROOT/fullcampaign/logs/go2_p2.log}"
mkdir -p "$DIR" "$(dirname "$LOG")"

case "$SCORING" in
  fsr|fsr-band) ;;
  *) echo "ABORT bad SCORING=$SCORING (want fsr|fsr-band)"; exit 1 ;;
esac

md5_now() { md5 -q "$BIN"; }
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 mismatch $M want $MD5_WANT"; exit 1; fi
log "md5 pre-lock OK $M"

run_one() {
  local f="$1" dir="$2" tlim="$3" scoring="$4" emit="$5" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  local -a cmd=("$BIN" "$f" --tlimit "$tlim" --json --scoring "$scoring" --max-bl "$MAX_BL")
  [ -n "$emit" ] && cmd+=(--emit-band "$emit")
  [ -n "$GUID_BAND" ] && cmd+=(--band "$GUID_BAND")
  [ -n "$EMIT_M1_FLOOR" ] && cmd+=(--emit-m1-floor "$EMIT_M1_FLOOR")
  if "${cmd[@]}" > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL $name (exit $?) -- removing partial $out"
  rm -f "$out"
}
export BIN LOG MAX_BL GUID_BAND EMIT_M1_FLOOR
export -f run_one log

LIST="/tmp/go2_p2_BR1_${COUNT}.list"
: > "$LIST"
for n in $(seq 1 "$COUNT"); do
  f="$ROOT/data/instances_full/$(printf 'BR1_%03d' "$n").txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> "$LIST"
done
N=$(wc -l < "$LIST" | tr -d ' ')
log "GO2_p2 set: $N files (expect $COUNT)"
if [ "$N" != "$COUNT" ]; then log "ABORT GO2_p2 set wrong size"; exit 1; fi

log "=== GO2 P2 start (scoring=$SCORING emit_band=${EMIT_BAND:-default} max_bl=$MAX_BL guid_band=${GUID_BAND:-default} emit_m1_floor=${EMIT_M1_FLOOR:-off} tlimit=$TLIMIT pool=$POOL count=$COUNT dir=$DIR) ==="
# shellcheck disable=SC2016
xargs -P "$POOL" -I{} bash -c \
  'run_one "$1" "$2" "$3" "$4" "$5"' _ {} "$DIR" "$TLIMIT" "$SCORING" "$EMIT_BAND" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
DONE_CNT=$(find "$DIR" -name '*.json' -size +1c | wc -l | tr -d ' ')
log "GO2 P2 done: $DONE_CNT result files under $DIR"

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- GO2_P2_COMPLETE"
