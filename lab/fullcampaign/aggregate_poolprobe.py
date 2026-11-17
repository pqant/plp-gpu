#!/usr/bin/env python3
"""cp-164 pool-M2 probe aggregator (POOLPROBE_BRIEF.md).

Reads results_poolprobe/{P0_vol,P1_minm2}/ and applies the pre-registered
decision map: poolmin = min m2 over the 12 P1 rows per instance; gap =
(v_P0 - v_P1)/v_P0 of the poolmin-achieving seed pair. Prints Q85/Qmean/Qgap
and the route (PATH-SEL / PATH-A / PATH-B). Handles both the aggregated
device-12 format ({K, rows:[...]}) and per-seed fallback files (_s<k>.json).
Offline-safe; run from anywhere (paths resolve relative to this file).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INSTANCES = ["BR1_%03d" % n for n in range(1, 26)]
HBAL_M2 = 8.50
Q85_BAR = 13          # >= 13/25 instances with poolmin <= 8.50
QMEAN_BAR = 13.0      # <= 13.0 routes to PATH-A, above -> PATH-B
QGAP_BAR = 0.03       # <= 3% volume trade is affordable at w2 <= 12


def load_rows(arm, name):
    """Return {seed: row_dict} for one instance under one arm."""
    d = os.path.join(HERE, "results_poolprobe", arm)
    agg = os.path.join(d, name + ".json")
    rows = {}
    if os.path.isfile(agg) and os.path.getsize(agg) > 1:
        with open(agg) as f:
            for r in json.load(f)["rows"]:
                rows[r["seed"]] = r
        return rows
    for s in range(12):
        p = os.path.join(d, "%s_s%d.json" % (name, s))
        if os.path.isfile(p) and os.path.getsize(p) > 1:
            with open(p) as f:
                r = json.load(f)
            rows[r["seed"]] = r
    return rows


def main():
    missing = []
    per_inst = []
    for name in INSTANCES:
        p0 = load_rows("P0_vol", name)
        p1 = load_rows("P1_minm2", name)
        if not p0 or not p1:
            missing.append(name)
            continue
        best_seed, best_m2 = min(
            ((s, r["m2"]) for s, r in p1.items()), key=lambda t: t[1])
        v1 = p1[best_seed]["volume_cm3"]
        v0 = p0[best_seed]["volume_cm3"]
        gap = max(0.0, (v0 - v1) / float(v0))
        per_inst.append({
            "name": name,
            "poolmin": best_m2,
            "seed": best_seed,
            "gap": gap,
            "m1_at_min": p1[best_seed].get("m1"),
            "n_rows": len(p1),
        })

    print("=== pool-M2 probe (pre-registered decision map, POOLPROBE_BRIEF.md) ===")
    if missing:
        print("VOID: %d instance(s) missing in one of the arms: %s"
              % (len(missing), ",".join(missing)))
        sys.exit(1)
    if any(r["n_rows"] < 12 for r in per_inst):
        print("WARN: instances with fewer than 12 rows: %s"
              % ",".join(r["name"] for r in per_inst if r["n_rows"] < 12))

    print("%-10s %9s %9s %9s %7s" % ("instance", "poolmin", "gap", "m1@min", "seed"))
    for r in per_inst:
        print("%-10s %9.2f %9.4f %9.3f %7d"
              % (r["name"], r["poolmin"], r["gap"],
                 r["m1_at_min"] if r["m1_at_min"] is not None else float("nan"),
                 r["seed"]))

    q85 = sum(1 for r in per_inst if r["poolmin"] <= HBAL_M2)
    qmean = sum(r["poolmin"] for r in per_inst) / len(per_inst)
    gaps = [r["gap"] for r in per_inst if r["poolmin"] <= HBAL_M2]
    qgap = (sum(gaps) / len(gaps)) if gaps else float("inf")

    hist = {}
    for r in per_inst:
        b = int(r["poolmin"] // 5) * 5
        hist[b] = hist.get(b, 0) + 1

    print("\nQ85   = %d/25 instances with poolmin <= %.2f (bar: >= %d)"
          % (q85, HBAL_M2, Q85_BAR))
    print("Qmean = %.2f (bars: <= %.1f -> PATH-A, else PATH-B)" % (qmean, QMEAN_BAR))
    print("Qgap  = %s (bar: <= %.2f)"
          % (("inf (no poolmin<=8.5 instances)" if not gaps else "%.4f" % qgap),
             QGAP_BAR))
    print("poolmin histogram (bucket=5): %s"
          % " ".join("%d-%d:%d" % (b, b + 4, hist[b]) for b in sorted(hist)))

    if q85 >= Q85_BAR and qgap <= QGAP_BAR:
        route = "PATH-SEL (selection fix only: band/w2 retune; hours)"
    elif qmean <= QMEAN_BAR:
        route = "PATH-A (guided-row decode; ~1 day)"
    else:
        route = "PATH-B (slide-repair kernel; ~2-3 days)"
    print("\nDECISION (pre-registered): %s" % route)

    # Secondary (report, no gate): M1 pool context from the D1 arm.
    d1 = os.path.join(HERE, "results_m2", "D1_w2_4")
    vals = []
    for name in INSTANCES:
        p = os.path.join(d1, name + ".json")
        if os.path.isfile(p):
            with open(p) as f:
                for r in json.load(f)["rows"]:
                    if r.get("m1_pool_max"):
                        vals.append(r["m1_pool_max"])
    if vals:
        print("secondary: mean m1_pool_max (D1, %d rows) = %.3f  (HBal BR1 per-class = 2.02)"
              % (len(vals), sum(vals) / len(vals)))


if __name__ == "__main__":
    main()
