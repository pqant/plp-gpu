#!/usr/bin/env bash
# diag_g1.sh - discriminate the G1 REGRESSION FAIL cause (cp-205).
# Two suspects: (H1) GO3/GO4 changed default behavior vs the BR27 pin
# 936f2d4; (H2) the BR27 champion was produced under pool=20 contention and
# the search is time-sensitive, so a solo re-run cannot match it by design.
# Method: build the 936f2d4 engine on Spark, run frozen CLI SOLO, re-run the
# GO4 binary SOLO again; then normalized comparisons (volatile fields
# excluded) across all four JSONs. Sequential to keep solo conditions.
set -u
cd $WORKSPACE/plp-parity/moopilot
D=diag; mkdir -p "$D"
CLI=(--tlimit 600 --json --scoring fsr-band --emit-band 0.03)
INST=data/instances_full/BR2_001.txt

echo "DIAG start $(date '+%F %T')"
# preserve the ../gpu relative include layout of the repo
g++ -O3 -std=c++17 "$D/stack/plp_stack_936.cpp" -o "$D/plp_stack_936" 2>"$D/build936.err" \
  || { echo "BUILD936 FAIL"; cat "$D/build936.err"; exit 1; }
md5sum "$D/plp_stack_936" | awk '{print "build936 md5 "$1}'

echo "run936 start $(date '+%F %T')"
"$D/plp_stack_936" "$INST" "${CLI[@]}" > "$D/run936.json" 2>"$D/run936.err"
echo "run936 rc=$? $(date '+%F %T')"

echo "reGO4 start $(date '+%F %T')"
./plp_stack "$INST" "${CLI[@]}" > "$D/re_go4.json" 2>"$D/re_go4.err"
echo "reGO4 rc=$? $(date '+%F %T')"

python3 - <<'EOF'
import json
VOL = ("time_s","wall_s","secs","t_s","elapsed")
def norm(p):
    try: d=json.load(open(p))
    except Exception as e: return ("UNREADABLE",str(e))
    def strip(o):
        if isinstance(o,dict): return {k:strip(v) for k,v in o.items() if k not in VOL}
        if isinstance(o,list): return [strip(v) for v in o]
        return o
    return strip(d)
def diff(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        out=[]
        for k in sorted(set(a)|set(b)):
            if k not in a: out.append(f"ONLY_B /{k}")
            elif k not in b: out.append(f"ONLY_A /{k}")
            else: out += diff(a[k],b[k])
        return out
    if isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b): return [f"LEN {len(a)} vs {len(b)}"]
        out=[]
        for x,y in zip(a,b): out += diff(x,y)
        return out
    return [] if a==b else ["VAL"]
files = {
 "go4a":   "fidelity/reg_frozen.json",          # GO4 solo run 1 (failed G1)
 "go4b":   "diag/re_go4.json",                  # GO4 solo run 2 (determinism)
 "b936":   "diag/run936.json",                  # 936f2d4 solo (code equality)
 "champ":  "../br27/results_br27/BR2/BR2_001.json",
}
n = {k: norm(v) for k,v in files.items()}
for a,b,tag in [("go4a","go4b","P2_DETERMINISM"),
                ("go4a","b936","P1_CODE_EQUALITY"),
                ("b936","champ","P3_936_MATCHES_CHAMPION")]:
    d = diff(n[a],n[b])
    print(tag, "PASS" if not d else f"FAIL {d[:8]}")
EOF
echo "DIAG done $(date '+%F %T')"
