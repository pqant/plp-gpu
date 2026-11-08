#!/usr/bin/env bash
# cp-183 program GO10 generation-side support-constraint grid (GO10_BRIEF.md,
# family ladder step 6 under the maintainer no-stop directive 2026-11-07):
# twelve frozen arms E01..E12 per instance on the LOCKED GO4 binary (no C++
# change). NEVER-SWEPT levers: --min-ns (block-assembly supporter minimum)
# and --min-fr below 96 are swept on top of the GO3 C01 base; the frozen
# GO5 dual-floor selector is extended additively over GO10  union  GO8  union  GO5  union 
# closed historical archives. Single round per family, never a re-roll.
#
# G1 grid-pilot continue gate: mean best-fill >= 93.0 AND >= 8/10 eligible.
# G2 campaign gate: mean fill >= 92.5 AND mean m1 >= 2.02 AND mean m2 <= 8.50
# AND C3 == 0. WIN (reported only if reached): mean fill >= 94.51.
#
# FROZEN arm table (GO10_BRIEF scope lock; BASE = C01 verbatim:
# --scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.03
# --emit-m1-floor 2.02 --archive 64; binary defaults min_fr 98 min_ns 3):
#   E01 min-ns 4                    E02 min-ns 5
#   E03 min-ns 4 min-fr 96          E04 min-ns 5 min-fr 96
#   E05 min-ns 4 min-fr 93          E06 min-fr 93 (no ns change)
#   E07 min-ns 6                    E08 min-ns 4 + stage-split 1:3
#   E09 min-ns 4 + archive 128      E10 min-ns 4 + max-bl 16000
#   E11 min-ns 4 + band 0.005       E12 min-fr 90 (pure loose-fr)
#
# Launch: STAGE=pilot COUNT=10 (BR1_001..010, dirs GO10_pilot_<arm>) or
# STAGE=campaign COUNT=100 (dirs GO10_campaign_<arm>). Arms sequential,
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
LOG="${LOG:-$ROOT/fullcampaign/logs/go10_${STAGE}.log}"
mkdir -p "$DIRBASE" "$(dirname "$LOG")"

md5_now() { md5 -q "$BIN"; }
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 mismatch $M want $MD5_WANT"; exit 1; fi
log "md5 pre-lock OK $M"

ARMS="F01 F02 F03 F04 F05 F06 F07 F08 F09 F10 F11 F12"
BASE="--scoring fsr-band --max-bl 8000 --band 0.010 --emit-band 0.03 --emit-m1-floor 2.02 --archive 64"
flags_F01="$BASE --debug-effort 4"
flags_F02="$BASE --debug-effort 8"
flags_F03="$BASE --debug-effort 16"
flags_F04="$BASE --debug-effort 64"
flags_F05="$BASE --stage-split 1:1"
flags_F06="$BASE --stage-split 2:1"
flags_F07="$BASE --stage-split 3:1"
flags_F08="$BASE --archive 128"
flags_F09="$BASE --archive 256"
flags_F10="$BASE --debug-effort 16 --stage-split 1:3"
flags_F11="$BASE --debug-effort 8 --archive 128"
flags_F12="$BASE --debug-effort 64 --min-fr 90"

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

LIST="/tmp/go10_BR1_${COUNT}.list"
: > "$LIST"
for n in $(seq 1 "$COUNT"); do
  f="$ROOT/data/instances_full/$(printf 'BR1_%03d' "$n").txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> "$LIST"
done
N=$(wc -l < "$LIST" | tr -d ' ')
log "GO10 set: $N files (expect $COUNT)"
if [ "$N" != "$COUNT" ]; then log "ABORT GO10 set wrong size"; exit 1; fi

for arm in $ARMS; do
  var="flags_$arm"
  extra="${!var}"
  dir="$DIRBASE/GO10_${STAGE}_${arm}"
  mkdir -p "$dir"
  M="$(md5_now)"
  if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 pre-$arm mismatch $M"; exit 1; fi
  log "=== GO10 $STAGE $arm start ($extra) dir=$dir ==="
  # shellcheck disable=SC2016
  xargs -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3"' _ {} "$dir" "$extra" < "$LIST" 2>>"$LOG" || log "xargs rc $?"
  DONE_CNT=$(find "$dir" -name '*.json' -size +1c | wc -l | tr -d ' ')
  M="$(md5_now)"
  if [ "$M" != "$MD5_WANT" ]; then log "ABORT md5 post-$arm mismatch $M"; exit 1; fi
  log "=== GO10 $STAGE $arm done: $DONE_CNT/$COUNT files, md5 post OK ==="
done
log "GO10_${STAGE}_COMPLETE"
