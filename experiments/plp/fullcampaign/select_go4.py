#!/usr/bin/env python3
"""GO4 frozen post-hoc selector (GO4_BRIEF.md, cp-178 -- rule registered
before any archive data was seen).

Pool per instance: GO4 candidates (the run's Pareto archive) + GO4 champion
+ GO2 P1/P2/P2-SWEEP champions + GO3 pilot champions (pilot instances).
eligible(c) <=> m1 >= 2.02 AND m2 <= 8.50 AND C3 clean for c's placements
(fsr_report predicate, TAU = 0.5). selected = argmax fill over eligible;
ties: m1 desc, m2 asc, arm order (GO4-cands, GO4-champ, sweep, p2, p1,
go3), insertion order. fallback = that instance's GO2_p2_sweep champion
verbatim (registered row 90.338 / 2.130 / 6.943). Means are reported over
the selected union fallback rows; the per-row source column is always
disclosed.

Pilot CONTINUE gate (GO4_BRIEF G1): mean best-fill over instances (best
eligible fill, or the fallback fill when none is eligible) >= 93.0 AND at
least 8/10 instances have an eligible candidate.

Usage:
    python select_go4.py --results results_guide/GO4_pilot --count 10
    python select_go4.py --results results_guide/GO4_campaign --count 100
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
ARM_ORDER = {"GO4-cands": 0, "GO4-champ": 1, "sweep": 2, "p2": 3, "p1": 4, "go3": 5}
BASE = os.path.dirname(os.path.abspath(__file__))
INST = os.path.join(BASE, "..", "data", "instances_full")
SRC_ARMS = {"sweep": "results_guide/GO2_p2_sweep",
            "p2": "results_guide/GO2_p2",
            "p1": "results_guide/GO2_p1",
            "go3": "results_guide/GO3_pilot"}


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
    ap.add_argument("--results", required=True)
    ap.add_argument("--count", type=int, required=True)
    args = ap.parse_args()

    rows = []
    for n in range(1, args.count + 1):
        name = "BR1_%03d" % n
        L, W, H = read_container(name, [INST])
        V = L * W * H
        pool = []
        gpath = os.path.join(args.results, name + ".json")
        if not os.path.isfile(gpath):
            print("MISSING GO4 result %s" % gpath)
            sys.exit(2)
        d = json.load(open(gpath))
        for i, x in enumerate(d.get("cands", [])):
            pool.append({"fill": 100.0 * x["v"] / V, "m1": x["m1"], "m2": x["m2"],
                         "placements": x["placements"], "arm": "GO4-cands", "seq": i,
                         "c3": c3_violations(x["placements"])})
        pool.append(champ_cand(d, V, "GO4-champ"))
        for arm in ("sweep", "p2", "p1", "go3"):
            p = os.path.join(BASE, SRC_ARMS[arm], name + ".json")
            if os.path.isfile(p):
                pool.append(champ_cand(json.load(open(p)), V, arm))
        elig = [c for c in pool if eligible(c)]
        elig.sort(key=lambda c: (-c["fill"], -c["m1"], c["m2"],
                                 ARM_ORDER[c["arm"]], c["seq"]))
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
    need = math.ceil(0.8 * args.count) if args.count == 10 else 0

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
    if args.count == 10:
        ok = bestfill_mean >= FILL_GATE_PILOT and n_sel >= need
        print("G1 PILOT GATE (mean best-fill >= %.1f AND >= %d/10 eligible): %s"
              % (FILL_GATE_PILOT, need, "GO -> campaign" if ok else "FAIL -> next family"))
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
