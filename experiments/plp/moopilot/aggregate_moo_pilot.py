#!/usr/bin/env python3
"""Aggregate the epsilon-constraint floor pilot vs published peers and the
paired BR27 baseline (cp-204, MOOPILOT_BRIEF.md).

Per (class, floor) cell over the first 20 instances: n, mean fill, M1, M2,
C3 violations (frozen select_go4 predicate, TAU = 0.5), fill rank among
methods with published fill, M1 rank among methods with published M1
(HIGHER M1 = better; support-count metric), paired deltas vs the BR27 rows
on the SAME 20 instance files, and the WIN flag: mean fill strictly above
both class-matched HB_BGM2003 and GRASP_MO AND mean M1 >= 1.14 (above every
published non-HBal peer M1). Peers from the committed Ramos 2015 scan
(corpus_scan_2026-11-08/pb_class_table.json). Prints ONE markdown table
(single-table rule). Usage: python aggregate_moo_pilot.py [RESULTS_DIR]
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PLP, "blockproof"))
sys.path.insert(0, os.path.join(PLP, "fullcampaign"))
from m1_metric import read_container  # noqa: E402
from select_go4 import c3_violations  # noqa: E402

PB = json.load(open(os.path.join(PLP, "fullcampaign", "corpus_scan_2026-11-08",
                                 "pb_class_table.json")))
FILL_PEERS = ("HBal", "HBR", "GAGB", "HE", "HB_BGM2003", "GRASP_MO")
M1_PEERS = ("HBal", "HBR", "HB_BGM2003", "GRASP_MO")  # GAGB/HE publish no M1
TAU = {"BR1": "2.02", "BR2": "2.22", "BR3": "2.20", "BR4": "2.10",
       "BR5": "2.09", "BR6": "2.04", "BR7": "1.92"}
# Committed BR1 measured rows (GO2_BRIEF.md P1 and P2-SWEEP verdicts,
# 100 instances each): printed as fixed reference rows for BR1.
BR1_REF = [
    ("frozen(GO2)", 100, 90.338, 2.130, 6.943, 0),
    ("scoring-off", 100, 94.293, 1.375, 9.371, 0),
]
BR27_DIR = os.path.join(PLP, "br27", "results_br27")
INST_DIR = os.path.join(PLP, "data", "instances_full")


def load_cell(cdir):
    """Return dict name -> (fill, m1, m2, c3) for complete cell JSONs."""
    rows = {}
    for p in sorted(glob.glob(os.path.join(cdir, "*.json"))):
        if os.path.getsize(p) < 2:
            continue
        name = os.path.basename(p)[:-5]
        dims = read_container(name, [INST_DIR])
        if dims is None:
            print(f"!! missing instance file {name}", file=sys.stderr)
            continue
        try:
            dd = json.load(open(p))
        except json.JSONDecodeError:
            print(f"!! partial json (retry next pull): {name}", file=sys.stderr)
            continue
        r = (dd.get("rows") or [dd])[0]
        if "volume_cm3" not in r:
            continue
        rows[name] = (100.0 * r["volume_cm3"] / (dims[0] * dims[1] * dims[2]),
                      r.get("m1", 0.0), r.get("m2", 0.0),
                      c3_violations(dd["placements"]))
    return rows


def load_br27_paired(cls, names):
    fills, m1s = [], []
    for name in names:
        p = os.path.join(BR27_DIR, cls, f"{name}.json")
        if not os.path.isfile(p) or os.path.getsize(p) < 2:
            continue
        try:
            dd = json.load(open(p))
        except json.JSONDecodeError:
            continue
        r = (dd.get("rows") or [dd])[0]
        dims = read_container(name, [INST_DIR])
        if dims is None or "volume_cm3" not in r:
            continue
        fills.append(100.0 * r["volume_cm3"] / (dims[0] * dims[1] * dims[2]))
        m1s.append(r.get("m1", 0.0))
    if not fills:
        return None, None
    return sum(fills) / len(fills), sum(m1s) / len(m1s)


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_moop")
    hdr = ["Class", "Floor", "n", "fill", "M1", "M2", "C3", "r_fill", "r_M1",
           "vs BGM", "vs GRASP", "d_fill/BR27", "d_M1/BR27", "WIN"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for ci in range(1, 8):
        cls = f"BR{ci}"
        idx = ci - 1
        bgm = float(PB["fill"]["HB_BGM2003"][idx])
        grasp = float(PB["fill"]["GRASP_MO"][idx])
        peer_fills = [float(PB["fill"][k][idx]) for k in FILL_PEERS
                      if PB["fill"].get(k, [None] * 6)[idx] not in (None, "-")]
        peer_m1s = [float(PB["M1"][k][idx]) for k in M1_PEERS
                    if PB.get("M1", {}).get(k, [None] * 6)[idx] not in (None, "-")]
        for floor in ("1.5", "1.7", "1.9", TAU[cls]):
            rows = load_cell(os.path.join(res, cls, f"f{floor}"))
            n = len(rows)
            if n == 0:
                lines.append("| " + " | ".join(
                    [cls, floor, "0"] + ["-"] * 11) + " |")
                continue
            mf = sum(v[0] for v in rows.values()) / n
            mm = sum(v[1] for v in rows.values()) / n
            mn = sum(v[2] for v in rows.values()) / n
            c3 = sum(v[3] for v in rows.values())
            r_fill = 1 + sum(1 for pf in peer_fills if pf > mf)
            r_m1 = 1 + sum(1 for pm in peer_m1s if pm > mm)
            bf_f, bm_f = load_br27_paired(cls, list(rows))
            win = "YES" if (mf > bgm and mf > grasp and mm >= 1.14) else "no"
            lines.append("| " + " | ".join([
                cls, floor, str(n), f"{mf:.3f}", f"{mm:.3f}", f"{mn:.3f}",
                str(c3), str(r_fill), str(r_m1),
                f"{mf - bgm:+.2f}", f"{mf - grasp:+.2f}",
                f"{mf - bf_f:+.3f}" if bf_f is not None else "-",
                f"{mm - bm_f:+.3f}" if bm_f is not None else "-",
                win,
            ]) + " |")
        if ci == 1:
            # Fixed committed reference rows (GO2_BRIEF.md, 100 instances).
            for label, rn, rf, rm1, rm2, rc3 in BR1_REF:
                r_fill = 1 + sum(1 for pf in peer_fills if pf > rf)
                r_m1 = 1 + sum(1 for pm in peer_m1s if pm > rm1)
                win = "YES" if (rf > bgm and rf > grasp and rm1 >= 1.14) else "no"
                lines.append("| " + " | ".join([
                    cls, label, str(rn), f"{rf:.3f}", f"{rm1:.3f}",
                    f"{rm2:.3f}", str(rc3), str(r_fill), str(r_m1),
                    f"{rf - bgm:+.2f}", f"{rf - grasp:+.2f}", "-", "-", win,
                ]) + " |")
    print("\n".join(lines))
    print(f"\npeers source: committed Ramos 2015 Tables 2.7/2.8 scan "
          f"(asof {PB.get('asof')}); C3 = frozen select_go4 predicate "
          f"(TAU=0.5); M1 HIGHER = better; r_fill/r_M1 = rank among methods "
          f"with published values (GAGB/HE publish no M1); d_* paired vs "
          f"BR27 rows on the SAME 20 instances; WIN = fill > both "
          f"BGM2003 and GRASP_MO AND M1 >= 1.14.")


if __name__ == "__main__":
    main()
