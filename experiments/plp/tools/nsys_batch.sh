#!/usr/bin/env bash
# nsys_batch.sh -- nsys profile 2a batch run for (freeze within the bound NEW file,
# maintainer decision 2026-10-06; frozen tools/nsys_pass.sh UNCHANGED).
# Per-pass counts lockstep pass = K row's all.
# usage: nsys_batch.sh [instance] [time_s] [K]   (default data/BR3_050.txt 10 8)
set -euo pipefail
cd "$(dirname "$0")/.."
INSTANCE="${1:-data/BR3_050.txt}"
T="${2:-10}"
K="${3:-8}"
TAG="tools_batch_$(date +%Y%m%d_%H%M%S)"
OUT="results/nsys_$TAG"
mkdir -p "$OUT"
nsys profile -t cuda -o "$OUT/run" --force-overwrite true \
    ./gpu/plp_gpu_cuda "$INSTANCE" --seed 0 --eps 0.3 --theta 0.9 --time "$T" --batch "$K" --json \
    > "$OUT/stdout.json"
# stdout.json = 1 JSON the line + nsys's own stdout the noise -> only first the line parse et
N="$(python3 -c 'import json,sys; print(json.loads(sys.stdin.readline())["n_passes"])' < "$OUT/stdout.json")"
nsys export --type sqlite --force-overwrite true -o "$OUT/run.sqlite" "$OUT/run.nsys-rep"
python3 tools/nsys_breakdown.py "$OUT/run.sqlite" "$N"
echo "RESULTS: $OUT"
