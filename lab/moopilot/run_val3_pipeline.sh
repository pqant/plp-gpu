#!/usr/bin/env bash
# run_val3_pipeline.sh - LVS B3 phase-reset seed-rotation wave orchestrator
# for Spark (cp-222, LVS_BRIEF.md "Waves": val3 = val2 pattern with the
# EXTRA change --val-phases 6, seq-rounds removed; B3 registered cp-220
# commit 035cddb, nPhases=6 table-registered parameter sets).
#
# Sequence (all stages RESUME-safe, mirrors run_val2_pipeline.sh):
#   (1) wait until the machine is idle (no in-flight moopilot wave, val2
#       pipeline included),
#   (2) build plp_stack_val from plp_stack_val.cpp (same g++ line, staged dir),
#   (3) G1 identity gate unless a stamp exists for this exact build md5,
#   (4) write BINARY_MD5_VAL,
#   (5) run VARIANT=val3s1..4 waves: EXTRA = lns200 + val-phases 6 with the
#       per-wave seed rotation (lns-seed/seq-seed/rcl-seed all = S). Decides
#       the BR7 gap left open by val2 (union BR7 89.973 vs row 90.44).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p "$ROOT/logs" "$ROOT/diag/val_gate"
LOG="$ROOT/logs/val3_pipeline.log"
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

LOCK="$ROOT/logs/val3_pipeline.lock"
if ! mkdir "$LOCK" 2>/dev/null; then log "ABORT lock exists $LOCK"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
log "=== val3 pipeline start ==="

# (1) idle wait: also covers the val2 pipeline (parent runner + its waves).
while pgrep -x plp_stack_tabu >/dev/null 2>&1 \
   || pgrep -x plp_stack_lns >/dev/null 2>&1 \
   || pgrep -x plp_stack_div >/dev/null 2>&1 \
   || pgrep -x plp_stack_val >/dev/null 2>&1 \
   || pgrep -f 'bash run_moo_lns1.sh' >/dev/null 2>&1 \
   || pgrep -f 'run_val2_pipeline' >/dev/null 2>&1 \
   || pgrep -f 'lnst1' >/dev/null 2>&1; do
  sleep 60
done
log "idle: no moopilot wave processes"

# (2) build (build_val staging: ../gpu resolves to $ROOT/gpu pinned header)
BUILD="$ROOT/build_val"
mkdir -p "$BUILD"
cp -f "$ROOT/plp_stack_val.cpp" "$BUILD/"
rm -f "$ROOT/plp_stack_val"
g++ -O3 -std=c++17 "$BUILD/plp_stack_val.cpp" -o "$ROOT/plp_stack_val" > "$ROOT/logs/val_build.err" 2>&1
if [ ! -x "$ROOT/plp_stack_val" ]; then log "ABORT build failed (see logs/val_build.err)"; exit 1; fi
M="$(md5sum "$ROOT/plp_stack_val" | awk '{print $1}')"
log "build md5 $M"

# (3)(4) G1 identity gate unless a stamp for this exact build exists
STAMP="$ROOT/diag/val_gate/GATE-PASS-$M"
if [ ! -f "$STAMP" ]; then
  GATE_ARGS_BASE="--tlimit 600 --json --scoring fsr-band --emit-band 0.03 --emit-m1-floor 1.3 --archive 500 --lns-rounds 20 --lns-k 6 --lns-seed 1 --rcl-seed 1 --rcl-theta 0.05"
  for spec in "BR5_001 8" "BR5_001 64" "BR6_002 8" "BR6_002 64"; do
    set -- $spec
    inst="$1"; de="$2"
    ( ./plp_stack_lns "data/instances_full/$inst.txt" $GATE_ARGS_BASE --debug-effort "$de" \
        > "diag/val_gate/${inst}_de${de}_lns.json" 2>"diag/val_gate/${inst}_de${de}_lns.err" ) &
    ( ./plp_stack_val "data/instances_full/$inst.txt" $GATE_ARGS_BASE --debug-effort "$de" \
        > "diag/val_gate/${inst}_de${de}_val.json" 2>"diag/val_gate/${inst}_de${de}_val.err" ) &
  done
  wait
  pass=0; fail=0
  for spec in "BR5_001 8" "BR5_001 64" "BR6_002 8" "BR6_002 64"; do
    set -- $spec
    inst="$1"; de="$2"
    if python3 gate_cmp_val.py "diag/val_gate/${inst}_de${de}_lns.json" "diag/val_gate/${inst}_de${de}_val.json" \
       && [ -s "diag/val_gate/${inst}_de${de}_lns.json" ] && [ -s "diag/val_gate/${inst}_de${de}_val.json" ]; then
      pass=$((pass+1)); log "gate OK $inst de=$de"
    else
      fail=$((fail+1)); log "gate FAIL $inst de=$de"
    fi
  done
  if [ "$fail" -ne 0 ] || [ "$pass" -ne 4 ]; then log "ABORT G1 gate $pass/4 (fail=$fail)"; exit 1; fi
  echo "$M $(date '+F %T')" > "$STAMP"
  log "G1 gate PASS 4/4, stamp written"
else
  log "gate stamp present for build $M, reusing"
fi
md5sum "$ROOT/plp_stack_val" | awk '{print $1}' > "$ROOT/BINARY_MD5_VAL"
log "BINARY_MD5_VAL written: $(cat "$ROOT/BINARY_MD5_VAL")"

# (5) seed-rotation waves (RESUME-safe: runner skips non-empty JSONs)
for S in 1 2 3 4; do
  log "=== wave val3s$S start ==="
  BIN="$ROOT/plp_stack_val" MD5_FILE="$ROOT/BINARY_MD5_VAL" \
  CLASSES="BR5 BR6 BR7" COUNT=20 TLIMIT=600 \
  VARIANT="val3s$S" \
  EXTRA="--lns-rounds 200 --lns-k 6 --lns-seed $S --val-phases 6 --rcl-seed $S --rcl-theta 0.05" \
  LOG="$ROOT/logs/moop_val3s$S.log" LEDGER="$ROOT/logs/moop_val3s${S}_ledger.tsv" \
  bash "$ROOT/run_moo_lns1.sh"
  log "=== wave val3s$S end ==="
done
log "=== VAL3_COMPLETE ==="
