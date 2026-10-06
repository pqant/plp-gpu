#!/usr/bin/env bash
# nsys_device.sh -- nsys profile 2b device-driven decode run for
# (freeze within the bound NEW file, Turn 4 precedent; frozen tools/nsys_batch.sh
# UNCHANGED). Per-pass counts lockstep pass = K row's all.
# Beklenen per-pass profil: launch 1 / sync 1 / h2d 0 / d2h 1.
# usage: nsys_device.sh [instance] [time_s] [K]   (default data/BR3_050.txt 10 16)
set -euo pipefail
cd "$(dirname "$0")/.."
INSTANCE="${1:-data/BR3_050.txt}"
T="${2:-10}"
K="${3:-16}"
TAG="tools_device_$(date +%Y%m%d_%H%M%S)"
OUT="results/nsys_$TAG"
mkdir -p "$OUT"
nsys profile -t cuda -o "$OUT/run" --force-overwrite true \
    ./gpu/plp_gpu_cuda "$INSTANCE" --seed 0 --eps 0.3 --theta 0.9 --time "$T" --device "$K" --json \
    > "$OUT/stdout.json"
# stdout.json = 1 JSON the line + nsys's own stdout the noise -> only first the line parse et
N="$(python3 -c 'import json,sys; print(json.loads(sys.stdin.readline())["n_passes"])' < "$OUT/stdout.json")"
nsys export --type sqlite --force-overwrite true -o "$OUT/run.sqlite" "$OUT/run.nsys-rep"
python3 tools/nsys_breakdown.py "$OUT/run.sqlite" "$N"
echo "RESULTS: $OUT"
