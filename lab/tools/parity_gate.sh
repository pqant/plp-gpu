#!/usr/bin/env bash
# parity_gate.sh -- bit-exact parity gate (GPU vs CPU), spec  section 7.
# usage: parity_gate.sh [instance]   (default data/BR3_050.txt)
# FAIL (rc=1) -> benchmark/nsys NOT RUN, candidate is rejected/back taken.
set -euo pipefail
cd "$(dirname "$0")/.."
INSTANCE="${1:-data/BR3_050.txt}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
./gpu/plp_gpu      "$INSTANCE" --seed 0 --eps 0 --no-theta --single-pass --json > "$WORK/cpu.json"
./gpu/plp_gpu_cuda "$INSTANCE" --seed 0 --eps 0 --no-theta --single-pass --json > "$WORK/gpu.json"
python3 tools/parity_diff.py "$WORK/gpu.json" "$WORK/cpu.json"
