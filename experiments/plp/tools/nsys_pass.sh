#!/usr/bin/env bash
# nsys_pass.sh -- nsys profile + sqlite export + per-pass breakdown.
# usage: nsys_pass.sh [instance] [time_s]   (default data/BR3_050.txt 10)
set -euo pipefail
cd "$(dirname "$0")/.."
INSTANCE="${1:-data/BR3_050.txt}"
T="${2:-10}"
TAG="tools_$(date +%Y%m%d_%H%M%S)"
OUT="results/nsys_$TAG"
mkdir -p "$OUT"
nsys profile -t cuda -o "$OUT/run" --force-overwrite true \
    ./gpu/plp_gpu_cuda "$INSTANCE" --seed 0 --eps 0.3 --theta 0.9 --time "$T" --json \
    > "$OUT/stdout.json"
# stdout.json = 1 JSON the line + nsys's own stdout the noise ("Collecting data..." etc.) -> only first the line parse et
N="$(python3 -c 'import json,sys; print(json.loads(sys.stdin.readline())["n_passes"])' < "$OUT/stdout.json")"
nsys export --type sqlite --force-overwrite true -o "$OUT/run.sqlite" "$OUT/run.nsys-rep"
python3 tools/nsys_breakdown.py "$OUT/run.sqlite" "$N"
echo "RESULTS: $OUT"
