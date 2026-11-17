#!/usr/bin/env python3
"""GO5 frozen post-hoc selector (GO5_BRIEF.md, rule registered cp-178 before
any GO5 data was seen; generalizes select_go4.py to the six-arm portfolio).

Pool per instance: union of (candidates + champion) of frozen arms A1..A6
over the instance, plus the GO4 pilot/campaign champions and the CLOSED
GO2 P1/P2/P2-SWEEP and GO3 pilot champion sources.
eligible(c) <=> m1_std >= 2.02 AND m2_pct <= 8.50 AND C3 clean for c's
placements (fsr_report predicate, TAU = 0.5). selected = argmax fill over
eligible; ties: m1 desc, m2 asc, arm order (A1-cands, A1-champ, A2-cands,
A2-champ, ..., A6-cands, A6-champ, go4, sweep, p2, p1, go3), insertion
order. fallback = that instance's GO2_p2_sweep champion verbatim (registered
row 90.338 / 2.130 / 6.943). Means are reported over the selected union
fallback rows; the per-row source column is always disclosed.

Gates (fixed BEFORE the first GO5 run, GO5_BRIEF):
  pilot    (count 10):  CONTINUE iff mean best-fill (eligible else fallback)
                        >= 93.0 AND >= 8/10 instances have an eligible cand.
  campaign (count 100): PASS iff mean fill >= 92.5 AND mean m1 >= 2.02 AND
                        mean m2 <= 8.50 AND C3 == 0; WIN reported only if
                        mean fill >= 94.51.

Usage:
    python select_go5.py --stage pilot --count 10
    python select_go5.py --stage campaign --count 100
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blockproof"))
from m1_metric import read_container  # noqa: E402
from collections import defaultdict  # noqa: E402

TAU = 0.5  # compile-time C3 support-ratio bound (fsr_report.py, plp_common.hpp)

M1_FLOOR = 2.02   # class-matched HBal BR1 M1 floor (Ramos 2015, Tables 2.7/2.8)
M2_CEIL = 8.50    # class-matched HBal BR1 M2 ceiling
FILL_GATE_PILOT = 93.0
ARMS = ("A1", "A2", "A3", "A4", "A5", "A6")
ARM_ORDER = {}
for _i, _a in enumerate(ARMS):
    ARM_ORDER["%s-cands" % _a] = 2 * _i
    ARM_ORDER["%s-champ" % _a] = 2 * _i + 1
for _j, _a in enumerate(("go4", "sweep", "p2", "p1", "go3")):
    ARM_ORDER[_a] = 2 * len(ARMS) + _j
BASE = os.path.dirname(os.path.abspath(__file__))
INST = os.path.join(BASE, "..", "data", "instances_full")
SRC_ARMS = {"sweep": "results_guide/GO2_p2_sweep",
            "p2": "results_guide/GO2_p2",
            "p1": "results_guide/GO2_p1",
            "go3": "results_guide/GO3_pilot"}
# GO8 additive extension (GO8_BRIEF cp-181): with --go8 the 12 frozen grid
# arms join the pool FIRST (arm order C01..C12, then A1..A6, then the
# closed archives); without the flag every GO5 mapping stays verbatim.
GO8_ARMS = ("C01", "C02", "C03", "C04", "C05", "C06",
            "C07", "C08", "C09", "C10", "C11", "C12")
ARM_ORDER_GO8 = {}
for _i, _a in enumerate(GO8_ARMS):
    ARM_ORDER_GO8["%s-cands" % _a] = 2 * _i
    ARM_ORDER_GO8["%s-champ" % _a] = 2 * _i + 1
for _i, _a in enumerate(ARMS):
    ARM_ORDER_GO8["%s-cands" % _a] = 2 * len(GO8_ARMS) + 2 * _i
    ARM_ORDER_GO8["%s-champ" % _a] = 2 * len(GO8_ARMS) + 2 * _i + 1
for _j, _a in enumerate(("go4", "sweep", "p2", "p1", "go3")):
    ARM_ORDER_GO8[_a] = 2 * len(GO8_ARMS) + 2 * len(ARMS) + _j
# GO9 additive extension (GO9_BRIEF cp-182): with --go9 the 12 frozen
# generation-side support-constraint arms E01..E12 join FIRST, then the GO8
# grid arms, then A1..A6, then the closed archives. Without the flag every
# GO5/GO8 mapping stays verbatim.
GO9_ARMS = ("E01", "E02", "E03", "E04", "E05", "E06",
            "E07", "E08", "E09", "E10", "E11", "E12")
ARM_ORDER_GO9 = {}
for _i, _a in enumerate(GO9_ARMS):
    ARM_ORDER_GO9["%s-cands" % _a] = 2 * _i
    ARM_ORDER_GO9["%s-champ" % _a] = 2 * _i + 1
_off = 2 * len(GO9_ARMS)
for _i, _a in enumerate(GO8_ARMS):
    ARM_ORDER_GO9["%s-cands" % _a] = _off + 2 * _i
    ARM_ORDER_GO9["%s-champ" % _a] = _off + 2 * _i + 1
_off += 2 * len(GO8_ARMS)
for _i, _a in enumerate(ARMS):
    ARM_ORDER_GO9["%s-cands" % _a] = _off + 2 * _i
    ARM_ORDER_GO9["%s-champ" % _a] = _off + 2 * _i + 1
_off += 2 * len(ARMS)
for _j, _a in enumerate(("go4", "sweep", "p2", "p1", "go3")):
    ARM_ORDER_GO9[_a] = _off + _j
# GO10 additive extension (GO10_BRIEF cp-183): with --go10 the 12 frozen
# single-knob arms F01..F12 join FIRST, then the GO9 arms E01..E12, then the
# GO8 grid arms, then A1..A6, then the closed archives. Without the flag
# every GO5/GO8/GO9 mapping stays verbatim.
GO10_ARMS = ("F01", "F02", "F03", "F04", "F05", "F06",
             "F07", "F08", "F09", "F10", "F11", "F12")
ARM_ORDER_GO10 = {}
for _i, _a in enumerate(GO10_ARMS):
    ARM_ORDER_GO10["%s-cands" % _a] = 2 * _i
    ARM_ORDER_GO10["%s-champ" % _a] = 2 * _i + 1
_off = 2 * len(GO10_ARMS)
for _i, _a in enumerate(GO9_ARMS):
    ARM_ORDER_GO10["%s-cands" % _a] = _off + 2 * _i
    ARM_ORDER_GO10["%s-champ" % _a] = _off + 2 * _i + 1
_off += 2 * len(GO9_ARMS)
for _i, _a in enumerate(GO8_ARMS):
    ARM_ORDER_GO10["%s-cands" % _a] = _off + 2 * _i
    ARM_ORDER_GO10["%s-champ" % _a] = _off + 2 * _i + 1
_off += 2 * len(GO8_ARMS)
for _i, _a in enumerate(ARMS):
    ARM_ORDER_GO10["%s-cands" % _a] = _off + 2 * _i
    ARM_ORDER_GO10["%s-champ" % _a] = _off + 2 * _i + 1
_off += 2 * len(ARMS)
for _j, _a in enumerate(("go4", "sweep", "p2", "p1", "go3")):
    ARM_ORDER_GO10[_a] = _off + _j
# GO13 additive extension (GO13_DESIGN.md cp-183): with --go13 the K=60
# frozen multi-start draws join the pool AFTER every existing mapping (the
# design locks "E/C/A order preserved, then GO13 rows by (seed, draw
# index)"; single seed 13 -> draw index order). Without the flag every
# GO5/GO8/GO9/GO10 mapping stays verbatim.
GO13_K = 60
ARM_ORDER_GO13 = dict(ARM_ORDER_GO10)
_off13 = max(ARM_ORDER_GO13.values()) + 1
for _i in range(GO13_K):
    ARM_ORDER_GO13["go13-d%03d-cands" % _i] = _off13 + 2 * _i
    ARM_ORDER_GO13["go13-d%03d-champ" % _i] = _off13 + 2 * _i + 1
GO4_DIRS = ("results_guide/GO4_campaign", "results_guide/GO4_pilot")


def c3_violations(placements):
    """Count elevated boxes whose support ratio falls below TAU.

    Mirrors fsr_report.support_ratios (frozen C3 predicate from
    plp_common.hpp check_feasible_one): supporters are boxes with their top
    face at the box bottom; the ratio is summed positive xy overlap area
    over the box footprint. Integer coordinates -> exact comparisons.
    """
    by_top = defaultdict(list)
    for p in placements:
        _, x, y, z, dx, dy, dz = p
        by_top[z + dz].append((x, y, dx, dy))
    bad = 0
    for p in placements:
        _, x, y, z, dx, dy, dz = p
        if z == 0:
            continue
        s = 0
        for sx, sy, sdx, sdy in by_top.get(z, ()):
            ox = min(x + dx, sx + sdx) - max(x, sx)
            if ox <= 0:
                continue
            oy = min(y + dy, sy + sdy) - max(y, sy)
            if oy > 0:
                s += ox * oy
        if s / (dx * dy) < TAU:
            bad += 1
    return bad


def champ_cand(d, V, arm):
    return {"fill": 100.0 * d["volume_cm3"] / V, "m1": d["m1"], "m2": d["m2"],
            "placements": d["placements"], "arm": arm, "seq": -1,
            "c3": c3_violations(d["placements"])}


def eligible(c):
    return c["m1"] >= M1_FLOOR and c["m2"] <= M2_CEIL and c["c3"] == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("pilot", "campaign"))
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--go8", action="store_true",
                    help="add the 12 frozen GO8 grid arms to the pool "
                         "(GO8_BRIEF cp-181); GO5 behaviour unchanged without")
    ap.add_argument("--go9", action="store_true",
                    help="add the 12 frozen GO9 support-constraint arms "
                         "E01..E12 to the pool, implies --go8 (GO9_BRIEF "
                         "cp-182); GO5/GO8 behaviour unchanged without")
    ap.add_argument("--go10", action="store_true",
                    help="add the 12 frozen GO10 single-knob arms F01..F12 "
                         "to the pool, implies --go9 (GO10_BRIEF cp-183); "
                         "GO5/GO8/GO9 behaviour unchanged without")
    ap.add_argument("--go13", action="store_true",
                    help="add the K=60 frozen GO13 multi-start draws to the "
                         "pool AFTER all existing arms, implies --go10 "
                         "(GO13_DESIGN.md cp-183); GO5/GO8/GO9/GO10 "
                         "behaviour unchanged without")
    args = ap.parse_args()
    if args.go13:
        args.go10 = True
    if args.go10:
        args.go9 = True
    if args.go9:
        args.go8 = True
    if args.go13:
        order_map = ARM_ORDER_GO13
    elif args.go10:
        order_map = ARM_ORDER_GO10
    elif args.go9:
        order_map = ARM_ORDER_GO9
    elif args.go8:
        order_map = ARM_ORDER_GO8
    else:
        order_map = ARM_ORDER

    rows = []
    for n in range(1, args.count + 1):
        name = "BR1_%03d" % n
        L, W, H = read_container(name, [INST])
        V = L * W * H
        pool = []
        if args.go10:
            for arm in GO10_ARMS:
                gpath = os.path.join(BASE, "results_guide",
                                     "GO10_%s_%s" % (args.stage, arm), name + ".json")
                if not os.path.isfile(gpath):
                    print("MISSING GO10 result %s" % gpath)
                    sys.exit(2)
                d = json.load(open(gpath))
                for i, x in enumerate(d.get("cands", [])):
                    pool.append({"fill": 100.0 * x["v"] / V, "m1": x["m1"],
                                 "m2": x["m2"], "placements": x["placements"],
                                 "arm": "%s-cands" % arm, "seq": i,
                                 "c3": c3_violations(x["placements"])})
                pool.append(champ_cand(d, V, "%s-champ" % arm))
        if args.go9:
            for arm in GO9_ARMS:
                gpath = os.path.join(BASE, "results_guide",
                                     "GO9_%s_%s" % (args.stage, arm), name + ".json")
                if not os.path.isfile(gpath):
                    print("MISSING GO9 result %s" % gpath)
                    sys.exit(2)
                d = json.load(open(gpath))
                for i, x in enumerate(d.get("cands", [])):
                    pool.append({"fill": 100.0 * x["v"] / V, "m1": x["m1"],
                                 "m2": x["m2"], "placements": x["placements"],
                                 "arm": "%s-cands" % arm, "seq": i,
                                 "c3": c3_violations(x["placements"])})
                pool.append(champ_cand(d, V, "%s-champ" % arm))
        if args.go8:
            for arm in GO8_ARMS:
                gpath = os.path.join(BASE, "results_guide",
                                     "GO8_%s_%s" % (args.stage, arm), name + ".json")
                if not os.path.isfile(gpath):
                    print("MISSING GO8 result %s" % gpath)
                    sys.exit(2)
                d = json.load(open(gpath))
                for i, x in enumerate(d.get("cands", [])):
                    pool.append({"fill": 100.0 * x["v"] / V, "m1": x["m1"],
                                 "m2": x["m2"], "placements": x["placements"],
                                 "arm": "%s-cands" % arm, "seq": i,
                                 "c3": c3_violations(x["placements"])})
                pool.append(champ_cand(d, V, "%s-champ" % arm))
        for arm in ARMS:
            gpath = os.path.join(BASE, "results_guide",
                                 "GO5_%s_%s" % (args.stage, arm), name + ".json")
            if not os.path.isfile(gpath):
                print("MISSING GO5 result %s" % gpath)
                sys.exit(2)
            d = json.load(open(gpath))
            for i, x in enumerate(d.get("cands", [])):
                pool.append({"fill": 100.0 * x["v"] / V, "m1": x["m1"], "m2": x["m2"],
                             "placements": x["placements"], "arm": "%s-cands" % arm,
                             "seq": i, "c3": c3_violations(x["placements"])})
            pool.append(champ_cand(d, V, "%s-champ" % arm))
        for gd in GO4_DIRS:
            p = os.path.join(BASE, gd, name + ".json")
            if os.path.isfile(p):
                pool.append(champ_cand(json.load(open(p)), V, "go4"))
        for arm in ("sweep", "p2", "p1", "go3"):
            p = os.path.join(BASE, SRC_ARMS[arm], name + ".json")
            if os.path.isfile(p):
                pool.append(champ_cand(json.load(open(p)), V, arm))
        if args.go13:
            for idx in range(GO13_K):
                gpath = os.path.join(BASE, "results_guide",
                                     "GO13_%s" % args.stage, name,
                                     "draw%03d.json" % idx)
                if not os.path.isfile(gpath):
                    print("MISSING GO13 result %s" % gpath)
                    sys.exit(2)
                d = json.load(open(gpath))
                for i, x in enumerate(d.get("cands", [])):
                    pool.append({"fill": 100.0 * x["v"] / V, "m1": x["m1"],
                                 "m2": x["m2"], "placements": x["placements"],
                                 "arm": "go13-d%03d-cands" % idx, "seq": i,
                                 "c3": c3_violations(x["placements"])})
                pool.append(champ_cand(d, V, "go13-d%03d-champ" % idx))
        elig = [c for c in pool if eligible(c)]
        elig.sort(key=lambda c: (-c["fill"], -c["m1"], c["m2"],
                                 order_map[c["arm"]], c["seq"]))
        fb = next(c for c in pool if c["arm"] == "sweep")  # registered fallback
        sel = elig[0] if elig else fb
        rows.append({"inst": name, "src": sel["arm"] if elig else "fallback(sweep)",
                     "fill": sel["fill"], "m1": sel["m1"], "m2": sel["m2"],
                     "c3": sel["c3"], "n_pool": len(pool), "n_elig": len(elig),
                     "bestfill": sel["fill"], "any_elig": bool(elig)})

    n = len(rows)
    fill = [r["fill"] for r in rows]
    m1 = [r["m1"] for r in rows]
    m2 = [r["m2"] for r in rows]
    c3_tot = sum(r["c3"] for r in rows)
    n_sel = sum(1 for r in rows if r["any_elig"])
    bestfill_mean = sum(r["bestfill"] for r in rows) / n
    need = math.ceil(0.8 * args.count) if args.stage == "pilot" else 0

    print("| instance | source | fill %% | M1 | M2 | C3 | pool | eligible |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %s | %s | %.3f | %.3f | %.2f | %d | %d | %d |"
              % (r["inst"], r["src"], r["fill"], r["m1"], r["m2"], r["c3"],
                 r["n_pool"], r["n_elig"]))
    print()
    print("n=%d  MEANS (selected union fallback): fill %.3f  m1 %.3f  m2 %.3f  C3 %d"
          % (n, sum(fill) / n, sum(m1) / n, sum(m2) / n, c3_tot))
    print("selected-by-chooser rows: %d/%d  fallback rows: %d" % (n_sel, n, n - n_sel))
    print("min fill %.2f  max fill %.2f  max m1 %.3f" % (min(fill), max(fill), max(m1)))
    print("mean best-fill (eligible else fallback): %.3f" % bestfill_mean)
    if args.stage == "pilot":
        ok = bestfill_mean >= FILL_GATE_PILOT and n_sel >= need
        print("G1 PORTFOLIO PILOT GATE (mean best-fill >= %.1f AND >= %d/%d eligible): %s"
              % (FILL_GATE_PILOT, need, n, "GO -> campaign" if ok else "FAIL -> ladder step 3"))
    else:
        ok = (sum(fill) / n >= 92.5 and sum(m1) / n >= M1_FLOOR
              and sum(m2) / n <= M2_CEIL and c3_tot == 0)
        win = sum(fill) / n >= 94.51
        print("G2 CAMPAIGN GATE (mean fill >= 92.5 AND m1 >= 2.02 AND m2 <= 8.50 AND C3 == 0): %s"
              % ("PASS" if ok else "FAIL"))
        print("WIN TARGET (reported only if reached): mean fill 94.51 -> %s"
              % ("REACHED" if win else "not reached"))


if __name__ == "__main__":
    main()
