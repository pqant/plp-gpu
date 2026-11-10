#!/usr/bin/env bash
# gate_run2.sh - completed gates runner (cp-205). G1 was redefined after a
# measured diagnosis (diag/diag.log): the BR27 champion JSON is NOT
# reproducible in solo even by its own 936f2d4 binary (pool=20 contention
# changes time-bounded search results), while 936-solo and GO4-solo are
# byte-identical under the frozen CLI (cross-build identity). G1 therefore
# asserts the EXISTING evidence: fidelity/reg_frozen.json (GO4 solo) equals
# diag/run936.json (936f2d4 solo) modulo volatile fields. G2/G3 unchanged.
# Appends to setup_gate.log; emits SETUP_DONE so the manager cron launches
# the pilot. Solo conditions: run nothing else on Spark while this runs.
set -e
cd $WORKSPACE/plp-parity/moopilot
LOGF=setup_gate.log
CLI=(--tlimit 600 --json --scoring fsr-band --emit-band 0.03)
INST=data/instances_full/BR2_001.txt

echo "G1 regression start $(date '+%F %T') [redefined cp-205: cross-build identity]" >> "$LOGF"
python3 - <<'EOF' >> "$LOGF" 2>&1
import json, sys
VOL = ("time_s","wall_s","secs","t_s","elapsed")
def norm(p):
    d = json.load(open(p))
    def strip(o):
        if isinstance(o,dict): return {k:strip(v) for k,v in o.items() if k not in VOL}
        if isinstance(o,list): return [strip(v) for v in o]
        return o
    return strip(d)
a = norm("fidelity/reg_frozen.json")
b = norm("diag/run936.json")
print("REGRESSION", "PASS" if a == b else "FAIL")
sys.exit(0 if a == b else 1)
EOF

echo "G2 smoke start $(date '+%F %T')" >> "$LOGF"
./plp_stack "$INST" "${CLI[@]}" --emit-m1-floor 1.5 > fidelity/smoke_f1.5.json 2> fidelity/smoke.err
python3 - <<'EOF' >> "$LOGF" 2>&1
import json, sys
d = json.load(open("fidelity/smoke_f1.5.json"))
r = (d.get("rows") or [d])[0]
ok = all(k in r for k in ("volume_cm3","m1","m2"))
print("SMOKE", "PASS" if ok else "FAIL", r.get("volume_cm3"), r.get("m1"), r.get("m2"))
sys.exit(0 if ok else 1)
EOF

echo "G3 fidelity start $(date '+%F %T')" >> "$LOGF"
./plp_stack "$INST" --tlimit 600 --json --scoring off > fidelity/fid_off.json 2>> fidelity/smoke.err
./plp_stack "$INST" --tlimit 600 --json --scoring off --emit-m1-floor 2.02 > fidelity/fid_floor.json 2>> fidelity/smoke.err
python3 - <<'EOF' >> "$LOGF" 2>&1
import json, sys
VOL = ("time_s","wall_s","secs","t_s","elapsed")
def norm(p):
    d = json.load(open(p))
    def strip(o):
        if isinstance(o,dict): return {k:strip(v) for k,v in o.items() if k not in VOL}
        if isinstance(o,list): return [strip(v) for v in o]
        return o
    return strip(d)
a = norm("fidelity/fid_off.json")
b = norm("fidelity/fid_floor.json")
print("FIDELITY", "PASS" if a == b else "FAIL")
sys.exit(0 if a == b else 1)
EOF

echo "SETUP_DONE $(date '+%F %T')" >> "$LOGF"
