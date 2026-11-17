#!/usr/bin/env bash
# run_val2_pipeline.sh - LVS B2 seed-rotation wave orchestrator for Spark
# (cp-220, LVS_BRIEF.md "Uretim form"). Staged beside run_moo_lns1.sh on the
# remote; the local repo is the source of truth (rsync before launch).
#
# Sequence (all stages RESUME-safe, re-running skips finished work):
#   (1) wait until the machine is idle (no in-flight moopilot wave),
#   (2) build plp_stack_val from plp_stack_val.cpp with the same g++ line as
#       moo_setup.sh (binary never synced from local),
#   (3) G1 identity gate: with every LVS knob off (val_eval=0, seq_rounds=0)
#       the val build must reproduce the plp_stack_lns JSON byte-identical
#       modulo volatile time fields on BR5_001/BR6_002 x debug-effort 8/64,
#       4/4 required (same args as the local cp-219 gate),
#   (4) write the BINARY_MD5_VAL pre-lock on gate pass,
#   (5) run VARIANT=val2s1..4 waves through run_moo_lns1.sh (CLASSES BR5 BR6
#       BR7, COUNT=20, TLIMIT=600): EXTRA = lns200 + seq-rounds 40 with the
#       per-wave seed rotation style of lnst1s1..4 (lns-seed/seq-seed/rcl-seed
#       all = S). The wave decides the B2 seed-rotation question left open by
#       the cp-219 smoke (seed1 raised the pool ceiling on all three classes,
#       seed2 drifted).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p "$ROOT/logs" "$ROOT/diag/val_gate"
LOG="$ROOT/logs/val2_pipeline.log"
log() { echo "$(date '+F %T') $*" | tee -a "$LOG"; }

LOCK="$ROOT/logs/val2_pipeline.lock"
if ! mkdir "$LOCK" 2>/dev/null; then log "ABORT lock exists $LOCK"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
log "=== val2 pipeline start ==="

# (1) idle wait: any wave binary or runner alive means wait. The lnst1 parent
# bash carries "lnst1" in its cmdline, so it is covered explicitly.
while pgrep -x plp_stack_tabu >/dev/null 2>&1 \
   || pgrep -x plp_stack_lns >/dev/null 2>&1 \
   || pgrep -x plp_stack_div >/dev/null 2>&1 \
   || pgrep -f 'bash run_moo_lns1.sh' >/dev/null 2>&1 \
   || pgrep -f 'lnst1' >/dev/null 2>&1; do
  sleep 60
done
log "idle: no moopilot wave processes"

# (2) build (staging dir so the cpp's #include "../gpu/plp_common.hpp" resolves
# to $ROOT/gpu/plp_common.hpp - the pinned fresh header; the plp-parity/gpu
# parent copy is stale (no plp::m1_std/m2_pct) and must stay untouched because
# frozen-engine builds resolve through it).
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
  log "=== wave val2s$S start ==="
  BIN="$ROOT/plp_stack_val" MD5_FILE="$ROOT/BINARY_MD5_VAL" \
  CLASSES="BR5 BR6 BR7" COUNT=20 TLIMIT=600 \
  VARIANT="val2s$S" \
  EXTRA="--lns-rounds 200 --lns-k 6 --lns-seed $S --seq-rounds 40 --seq-seed $S --rcl-seed $S --rcl-theta 0.05" \
  LOG="$ROOT/logs/moop_val2s$S.log" LEDGER="$ROOT/logs/moop_val2s${S}_ledger.tsv" \
  bash "$ROOT/run_moo_lns1.sh"
  log "=== wave val2s$S end ==="
done
log "=== VAL2_COMPLETE ==="
