#!/usr/bin/env bash
# Gate 3.4 progress check: completed/total per variant + last log lines.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/gate34/results
cnt() { [ -d "$1" ] && ls "$1"/*.json 2>/dev/null | wc -l | tr -d ' ' || echo 0; }
echo "V0 (gpu, 12x300s):   $(cnt $OUT/V0)/180"
echo "V1 (cpu, 12x300s):   $(cnt $OUT/V1)/180"
echo "V2 (gpu, 10x120s):   $(cnt $OUT/V2)/150"
echo "V3 (gpu, 1 pass):    $(cnt $OUT/V3)/15"
echo "speedup_gpu (3 reps): $(cnt $OUT/speedup_gpu)/45"
echo "speedup_cpu (3 reps): $(cnt $OUT/speedup_cpu)/45"
for m in gpu cpu; do
  f=$ROOT/gate34/logs/$m.log
  if [ -f "$f" ]; then
    echo "--- $m.log (last 3) ---"
    tail -3 "$f"
  fi
done
pgrep -f run_gate34.sh >/dev/null && echo "RUNNING" || echo "NOT RUNNING"
