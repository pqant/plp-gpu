#!/usr/bin/env bash
# GO12 pre-C++ probe driver: upper-bound residual-fill CP-SAT over the same
# 30 frozen GO5_pilot champions used by the GO7 prototype (arms A2,A5,A6 x
# BR1_001..010). Registers nothing; measurement only. Output:
# logs/go12_probe30.jsonl (append per case).
set -u
cd "$(dirname "$0")"
PY=$HOME/arid/connector/packages/paper-forge/.venv/bin/python
OUT=logs/go12_probe30.jsonl
SEC=${SEC:-30}
: > "$OUT"
for arm in A2 A5 A6; do
  for i in $(seq -w 1 10); do
    inst="BR1_0$i"
    j="results_guide/GO5_pilot_$arm/$inst.json"
    txt="../data/instances_full/$inst.txt"
    if [ ! -f "$j" ] || [ ! -f "$txt" ]; then
      echo "{\"instance\":\"$inst\",\"arm\":\"$arm\",\"error\":\"missing input\"}" >> "$OUT"
      continue
    fi
    line=$("$PY" go12_cpsat.py "$j" --inst "$txt" --seconds "$SEC" 2>/dev/null | tail -1)
    if [ -n "$line" ]; then
      echo "$line" | "$PY" -c "import json,sys; d=json.load(sys.stdin); d['arm']='$arm'; d['instance']='$inst'; print(json.dumps(d))" >> "$OUT"
    else
      echo "{\"arm\":\"$arm\",\"instance\":\"$inst\",\"error\":\"run\"}" >> "$OUT"
    fi
  done
done
echo GO12_PROBE30_COMPLETE >> "$OUT"
