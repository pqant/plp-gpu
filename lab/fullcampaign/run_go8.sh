#!/usr/bin/env bash
# cp-181 program GO8 per-instance frozen config grid (GO8_BRIEF.md, family
# ladder step 5 under the maintainer no-stop directive 2026-11-07): twelve
# frozen arms C01..C12 per instance on the LOCKED GO4 binary (no C++
# change). GO3's constrained-emission bundle (max-bl 8000, --emit-m1-floor,
# tight band) is swept PER-INSTANCE against GO5's six shared arms; the
# frozen GO5 dual-floor selector is extended additively over GO8  union  GO5  union 
# closed historical archives. Single round per family, never a re-roll.
#
# G1 grid-pilot continue gate: mean best-fill >= 93.0 AND >= 8/10 eligible.
# G2 campaign gate: mean fill >= 92.5 AND mean m1 >= 2.02 AND mean m2 <= 8.50
# AND C3 == 0. WIN (reported only if reached): mean fill >= 94.51.
#
# FROZEN arm table (GO8_BRIEF scope lock; binary defaults otherwise:
# min_fr 98 / min_ns 3 / stage-split 1:2 / band 0.015):
#   C01 band0.010 emit0.03 floor2.02   C02 band0.015 emit0.03 floor2.02
#   C03 band0.010 emit0.02 floor2.02   C04 band0.015 emit0.02 floor2.02
#   C05 band0.005 emit0.03 floor2.02   C06 band0.010 emit0.015 floor2.02
#   C07 band0.010 emit0.03 floor2.10   C08 band0.010 emit0.03 (no floor)
#   C09 C01 + min-fr 96                 C10 C01 + stage-split 1:3
#   C11 mode-1 lex (scoring fsr)        C12 scoring-off (cap 8000)
#
# Launch: STAGE=pilot COUNT=10 (BR1_001..010, dirs GO8_pilot_<arm>) or
# STAGE=campaign COUNT=100 (dirs GO8_campaign_<arm>). Arms sequential,
# instances parallel (POOL=10). Resume-safe (non-empty JSON skipped);
# md5 pre + post per arm; detached nohup at launch (cp-175).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"        # experiments/plp
BIN="$ROOT/stack/plp_stack"
MD5_WANT=12a917d0a3675e6033197c717516be02      # LOCKED GO4 build
TLIMIT="${TLIMIT:-600}"                         # registered per-instance cap
POOL="${POOL:-10}"
STAGE="${STAGE:-pilot}"                         # pilot|campaign
COUNT="${COUNT:-10}"
DIRBASE="${DIRBASE:-$ROOT/fullcampaign/results_guide}"
LOG="${LOG:-$ROOT/fullcampaign/logs/go8_${STAGE}.log}"
mkdir -p "$DIRBASE" "$(dirname "$LOG")"

md5_now() { md5 -q "$BIN"; }
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 mismatch $M want $MD5_WANT"; exit 1; fi
log "md5 pre-lock OK $M"

ARMS="C01 C02 C03 C04 C05 C06 C07 C08 C09 C10 C11 C12"
FLOOR="--emit-m1-floor 2.02"
flags_C01="--scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.03  $FLOOR --archive 64"
flags_C02="--scoring fsr-band --max-bl 8000 --band 0.015 --emit-band 0.03  $FLOOR --archive 64"
flags_C03="--scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.02  $FLOOR --archive 64"
flags_C04="--scoring fsr-band --max-bl 8000 --band 0.015 --emit-band 0.02  $FLOOR --archive 64"
flags_C05="--scoring fsr-band --max-bl 8000 --band 0.005 --emit-band 0.03  $FLOOR --archive 64"
flags_C06="--scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.015 $FLOOR --archive 64"
flags_C07="--scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.03  --emit-m1-floor 2.10 --archive 64"
flags_C08="--scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.03  --archive 64"
flags_C09="--scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.03  $FLOOR --min-fr 96 --archive 64"
flags_C10="--scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.03  $FLOOR --stage-split 1:3 --archive 64"
flags_C11="--scoring fsr --max-bl 8000 --emit-band 0.03"
flags_C12="--scoring off --max-bl 8000"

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

LIST="/tmp/go8_BR1_${COUNT}.list"
: > "$LIST"
for n in $(seq 1 "$COUNT"); do
  f="$ROOT/data/instances_full/$(printf 'BR1_%03d' "$n").txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> "$LIST"
done
N=$(wc -l < "$LIST" | tr -d ' ')
log "GO8 set: $N files (expect $COUNT)"
if [ "$N" != "$COUNT" ]; then log "ABORT GO8 set wrong size"; exit 1; fi

for arm in $ARMS; do
  var="flags_$arm"
  extra="${!var}"
  dir="$DIRBASE/GO8_${STAGE}_${arm}"
  mkdir -p "$dir"
  M="$(md5_now)"
  if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 pre-$arm mismatch $M"; exit 1; fi
  log "=== GO8 $STAGE $arm start ($extra) dir=$dir ==="
  # shellcheck disable=SC2016
  xargs -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3"' _ {} "$dir" "$extra" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
  DONE_CNT=$(find "$dir" -name '*.json' -size +1c | wc -l | tr -d ' ')
  M="$(md5_now)"
  if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 post-$arm mismatch $M"; exit 1; fi
  log "=== GO8 $STAGE $arm done: $DONE_CNT/$COUNT files, md5 post OK ==="
done
log "GO8_${STAGE}_COMPLETE"
