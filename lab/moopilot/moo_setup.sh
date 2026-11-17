#!/usr/bin/env bash
# Remote-side bootstrap + pre-launch gates for the epsilon-constraint pilot
# (cp-204 REVISED; run by sync_build_moo.sh via nohup). The pilot builds the
# CURRENT committed engine source (stack/plp_stack.cpp pinned 5db64d5 by the
# sync script; --emit-m1-floor exists, all new levers default off) because
# the BR27-pinned 936f2d4 binary predates GO3 (measured "unknown arg").
# Gates (all must pass; set -e aborts before SETUP_DONE on any FAIL):
#   G1 REGRESSION (REDEFINED cp-205, measured basis diag/diag.log): build
#      the BR27-pinned 936f2d4 engine too (ref/) and require the frozen
#      BR27 CLI (no floor) on BR2_001 to be byte-identical between the two
#      builds (volatile time fields excluded), both run SOLO. Proves the
#      pilot lever is behavior-neutral when off. The original gate compared
#      against the committed BR27 champion JSON; that is unachievable by
#      construction - measured 2026-11-10: the champion was produced under
#      pool=20 contention and even the untouched 936f2d4 binary cannot
#      reproduce it in solo (time-bounded search), while 936-solo == GO4-solo
#      exactly. Solo conditions matter for all gates: run nothing else here.
#   G2 SMOKE: --emit-m1-floor 1.5 emission on BR2_001 produces valid JSON.
#   G3 FIDELITY: --scoring off with vs without --emit-m1-floor identical
#      (mode-0 no-op proof; the floor branch lives in mode-2 only).
set -e
cd $WORKSPACE/plp-parity
ROOT=$WORKSPACE/plp-parity/moopilot
mkdir -p "$ROOT/logs" "$ROOT/fidelity"
ln -sfn ../br27/data "$ROOT/data"
cd "$ROOT"

echo "build start $(date '+%F %T')"
g++ -O3 -std=c++17 stack/plp_stack.cpp -o plp_stack
md5sum plp_stack | awk '{print $1}' > BINARY_MD5
echo "build md5 $(cat BINARY_MD5)"

echo "G1 regression start $(date '+%F %T') [cross-build identity]"
g++ -O3 -std=c++17 ref/stack/plp_stack_ref.cpp -o ref/plp_stack_ref
md5sum ref/plp_stack_ref | awk '{print "ref md5 "$1}'
./plp_stack data/instances_full/BR2_001.txt --tlimit 600 --json \
  --scoring fsr-band --emit-band 0.03 > fidelity/reg_frozen.json 2> fidelity/reg.err
./ref/plp_stack_ref data/instances_full/BR2_001.txt --tlimit 600 --json \
  --scoring fsr-band --emit-band 0.03 > fidelity/reg_ref.json 2> fidelity/reg_ref.err
python3 - <<'EOF'
import json, sys
VOL = ("time_s", "wall_s", "secs", "t_s", "elapsed")
def norm(p):
    d = json.load(open(p))
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in VOL}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    return strip(d)
a = norm("fidelity/reg_frozen.json")
b = norm("fidelity/reg_ref.json")
print("REGRESSION", "PASS" if a == b else "FAIL")
sys.exit(0 if a == b else 1)
EOF

echo "G2 smoke start $(date '+%F %T')"
./plp_stack data/instances_full/BR2_001.txt --tlimit 600 --json \
  --scoring fsr-band --emit-band 0.03 --emit-m1-floor 1.5 \
  > fidelity/smoke_f1.5.json 2> fidelity/smoke.err
python3 - <<'EOF'
import json, sys
d = json.load(open("fidelity/smoke_f1.5.json"))
r = (d.get("rows") or [d])[0]
ok = all(k in r for k in ("volume_cm3", "m1", "m2"))
print("SMOKE", "PASS" if ok else "FAIL", r.get("volume_cm3"), r.get("m1"), r.get("m2"))
sys.exit(0 if ok else 1)
EOF

echo "G3 fidelity start $(date '+%F %T')"
./plp_stack data/instances_full/BR2_001.txt --tlimit 600 --json \
  --scoring off > fidelity/fid_off.json 2>> fidelity/smoke.err
./plp_stack data/instances_full/BR2_001.txt --tlimit 600 --json \
  --scoring off --emit-m1-floor 2.02 > fidelity/fid_floor.json 2>> fidelity/smoke.err
python3 - <<'EOF'
import json, sys
VOL = ("time_s", "wall_s", "secs", "t_s", "elapsed")
def norm(p):
    d = json.load(open(p))
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in VOL}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    return strip(d)
a = norm("fidelity/fid_off.json")
b = norm("fidelity/fid_floor.json")
print("FIDELITY", "PASS" if a == b else "FAIL")
sys.exit(0 if a == b else 1)
EOF
echo "SETUP_DONE $(date '+%F %T')"
