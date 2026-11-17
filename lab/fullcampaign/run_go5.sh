#!/usr/bin/env bash
# cp-179 program GO5 portfolio-arm pilot/campaign (GO5_BRIEF.md, registered
# cp-178 as family ladder step 2 after the GO4 G1 pilot FAIL): six frozen
# arms per instance on the LOCKED GO4 binary (no C++ change); mode-2 arms
# archive (--archive 64), scoring-off arm contributes its champion only.
# select_go5.py applies the frozen dual-floor rule post-hoc over the union
# pool plus the CLOSED GO4/GO2/GO3 champion sources. maintainer mandate:
# "try other methods until we win". Single round per family, never a re-roll.
#
# G1 pilot continue gate: mean best-fill >= 93.0 AND >= 8/10 eligible.
# G2 campaign gate: mean fill >= 92.5 AND mean m1 >= 2.02 AND mean m2 <= 8.50
# AND C3 == 0. WIN (reported only if reached): mean fill >= 94.51.
#
# FROZEN arm table (GO5_BRIEF scope lock -- no knob changes after numbers are
# seen; binary defaults otherwise: min_fr 98 / min_ns 3 / stage-split 1:2 /
# band 0.015; the binary ignores --archive outside mode 2):
#   A1 GO4-verbatim        A2 emit-band 0.015      A3 min-fr 96
#   A4 stage-split 1:3     A5 mode-1 lex           A6 scoring-off (cap 8000)
#
# Launch: STAGE=pilot COUNT=10 (BR1_001..010, dirs GO5_pilot_<arm>) or
# STAGE=campaign COUNT=100 (dirs GO5_campaign_<arm>). Arms run sequentially,
# instances in parallel (POOL=10). Resume-safe (non-empty JSON skipped);
# md5 pre + post per arm launch; detached nohup at launch (cp-175).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"        # experiments/plp
BIN="$ROOT/stack/plp_stack"
MD5_WANT=12a917d0a3675e6033197c717516be02      # LOCKED GO4 build
TLIMIT="${TLIMIT:-600}"                         # registered per-instance cap
POOL="${POOL:-10}"
STAGE="${STAGE:-pilot}"                         # pilot|campaign
COUNT="${COUNT:-100}"
DIRBASE="${DIRBASE:-$ROOT/fullcampaign/results_guide}"
LOG="${LOG:-$ROOT/fullcampaign/logs/go5_${STAGE}.log}"
mkdir -p "$DIRBASE" "$(dirname "$LOG")"

md5_now() { md5 -q "$BIN"; }
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 mismatch $M want $MD5_WANT"; exit 1; fi
log "md5 pre-lock OK $M"

ARMS="A1 A2 A3 A4 A5 A6"
flags_A1="--scoring fsr-band --max-bl 8000 --emit-band 0.03 --archive 64"
flags_A2="--scoring fsr-band --max-bl 8000 --emit-band 0.015 --archive 64"
flags_A3="--scoring fsr-band --max-bl 8000 --emit-band 0.03 --min-fr 96 --archive 64"
flags_A4="--scoring fsr-band --max-bl 8000 --emit-band 0.03 --stage-split 1:3 --archive 64"
flags_A5="--scoring fsr --max-bl 8000 --emit-band 0.03"
flags_A6="--scoring off --max-bl 8000"

run_one() {
  local f="$1" dir="$2" extra="$3" out name
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  # shellcheck disable=SC2086
  if "$BIN" "$f" --tlimit "$TLIMIT" --json $extra > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL $name [$extra] (exit $?) -- removing partial $out"
  rm -f "$out"
}
export BIN LOG TLIMIT
export -f run_one log

LIST="/tmp/go5_BR1_${COUNT}.list"
: > "$LIST"
for n in $(seq 1 "$COUNT"); do
  f="$ROOT/data/instances_full/$(printf 'BR1_%03d' "$n").txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> "$LIST"
done
N=$(wc -l < "$LIST" | tr -d ' ')
log "GO5 set: $N files (expect $COUNT)"
if [ "$N" != "$COUNT" ]; then log "ABORT GO5 set wrong size"; exit 1; fi

for arm in $ARMS; do
  var="flags_$arm"
  extra="${!var}"
  dir="$DIRBASE/GO5_${STAGE}_${arm}"
  mkdir -p "$dir"
  M="$(md5_now)"
  if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 pre-$arm mismatch $M"; exit 1; fi
  log "=== GO5 $STAGE $arm start ($extra) dir=$dir ==="
  # shellcheck disable=SC2016
  xargs -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3"' _ {} "$dir" "$extra" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
  DONE_CNT=$(find "$dir" -name '*.json' -size +1c | wc -l | tr -d ' ')
  M="$(md5_now)"
  if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 post-$arm mismatch $M"; exit 1; fi
  log "=== GO5 $STAGE $arm done: $DONE_CNT/$COUNT files, md5 post OK ==="
done
log "GO5_${STAGE}_COMPLETE"
