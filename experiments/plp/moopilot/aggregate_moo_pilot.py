#!/usr/bin/env python3
"""Aggregate the epsilon-constraint floor pilot vs published peers and the
paired BR27 baseline (cp-204, MOOPILOT_BRIEF.md).

Layout (cp-205, maintainer terminal-readability directive): ONE horizontal
markdown table - rows are methods (six published peers + our pilot cells +
fixed BR1 reference rows), columns are metrics (n, fill, M1, M2, C3, WIN).
Wide 20-column layouts are banned (they wrap unreadably in the terminal).
Per (class, floor) cell over the first 20 instances: n (starred while
incomplete < 20), mean fill/M1/M2, C3 violations (frozen select_go4
predicate, TAU = 0.5), WIN flag: mean fill strictly above both class-matched
HB_BGM2003 and GRASP_MO and mean M1 >= 1.14. Our cells carry the class
leader's square on fill/M1 (none when we lead that metric); peers print
published values as-is (GAGB/HE publish no M1; no peer publishes M2/C3).
Peers from the committed Ramos 2015 scan
(corpus_scan_2026-11-08/pb_class_table.json). Usage:
python aggregate_moo_pilot.py [RESULTS_DIR]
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
PEERS = ("HB_BGM2003", "GRASP_MO", "HBal", "HBR", "GAGB", "HE")  # row order
PEER_LABEL = {"HBal": "HBal", "HBR": "HBR", "GAGB": "GAGB", "HE": "HE",
              "HB_BGM2003": "BGM2003", "GRASP_MO": "GRASP_MO"}
SQUARE = {"HBal": "🟦", "HBR": "🟨", "GAGB": "🟪", "HE": "🟧",
          "HB_BGM2003": "🟫", "GRASP_MO": "🟩"}
FILL_PEERS = ("HBal", "HBR", "GAGB", "HE", "HB_BGM2003", "GRASP_MO")
M1_PEER_KEYS = ("HBal", "HBR", "HB_BGM2003", "GRASP_MO")  # GAGB/HE publish no M1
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


def pval(d, peer, idx):
    v = (d or {}).get(peer)
    if not v or idx >= len(v):
        return None
    s = v[idx]
    if s in (None, "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def pstr(d, peer, idx):
    v = (d or {}).get(peer)
    if not v or idx >= len(v) or v[idx] in (None, "-"):
        return "-"
    return str(v[idx])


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
    lines = ["| CLASS | Row | n | fill | M1 | M2 | C3 | WIN |",
             "|" + "---|" * 8]
    wins = 0
    for ci in range(1, 8):
        cls = f"BR{ci}"
        idx = ci - 1
        best_f = max((v for v in (pval(PB["fill"], p, idx) for p in FILL_PEERS)
                      if v is not None), default=None)
        best_m = max((v for v in (pval(PB["M1"], p, idx) for p in M1_PEER_KEYS)
                      if v is not None), default=None)
        lead_f = next((p for p in FILL_PEERS
                       if pval(PB["fill"], p, idx) == best_f), None)
        lead_m = next((p for p in M1_PEER_KEYS
                       if pval(PB["M1"], p, idx) == best_m), None)
        bgm = pval(PB["fill"], "HB_BGM2003", idx) or 0.0
        grasp = pval(PB["fill"], "GRASP_MO", idx) or 0.0
        for p in PEERS:
            lines.append(f"| {cls} | {PEER_LABEL[p]} | - | "
                         f"{pstr(PB['fill'], p, idx)} | "
                         f"{pstr(PB.get('M1'), p, idx)} | - | - | - |")
        for floor in ("1.5", "1.7", "1.9", TAU[cls]):
            rows = load_cell(os.path.join(res, cls, f"f{floor}"))
            n = len(rows)
            if n == 0:
                lines.append(f"| {cls} | floor {floor} | 0* | - | - | - | - | no |")
                continue
            mf = sum(v[0] for v in rows.values()) / n
            mm = sum(v[1] for v in rows.values()) / n
            mn = sum(v[2] for v in rows.values()) / n
            c3 = sum(v[3] for v in rows.values())
            sq_f = "" if best_f is None or mf > best_f else SQUARE[lead_f]
            sq_m = "" if best_m is None or mm > best_m else SQUARE[lead_m]
            win = mf > bgm and mf > grasp and mm >= 1.14
            wins += 1 if win else 0
            cells = [cls, f"floor {floor}", f"{n}{'*' if n < 20 else ''}",
                     f"{sq_f}{mf:.3f}", f"{sq_m}{mm:.3f}", f"{mn:.3f}",
                     str(c3), "YES" if win else "no"]
            if win:
                lines.append("| " + " | ".join(f"**{c}**" for c in cells) + " |")
            else:
                lines.append("| " + " | ".join(cells) + " |")
        if ci == 1:
            # Fixed committed reference rows (GO2_BRIEF.md, 100 instances).
            for label, rn, rf, rm1, rm2, rc3 in BR1_REF:
                sq_f = "" if best_f is None or rf > best_f else SQUARE[lead_f]
                sq_m = "" if best_m is None or rm1 > best_m else SQUARE[lead_m]
                win = rf > bgm and rf > grasp and rm1 >= 1.14
                wins += 1 if win else 0
                cells = [cls, label, str(rn), f"{sq_f}{rf:.3f}",
                         f"{sq_m}{rm1:.3f}", f"{rm2:.3f}", str(rc3),
                         "YES" if win else "no"]
                if win:
                    lines.append("| " + " | ".join(f"**{c}**" for c in cells) + " |")
                else:
                    lines.append("| " + " | ".join(cells) + " |")
    print("\n".join(lines))
    if wins:
        print(f"\nWIN CANDIDATE: {wins} row - fill > BGM2003 and GRASP_MO and "
              f"M1 >= 1.14. n=100 full campaign in order.")
    print(f"\nsatir order: BGM2003 and GRASP_MO once (arrival required), "
          "sonra other literatur, sonra bizim floor cells. Peer "
          "the row Ramos 2015 Table 2.7/2.8 (asof "
          f"{PB.get('asof')}); GAGB/HE M1 does not publish; peer M2/C3 does not publish "
          "(kolon missing demek -). M1 HIGH is better; C3 = select_go4 overhang "
          "violation (TAU=0.5). WIN = fill > BGM2003 and fill > GRASP_MO and "
          "M1 >= 1.14. n* = cell not completed (n/20). Square = o metrikin "
          "CLASS lideri; leading bizsek square missing.")


if __name__ == "__main__":
    main()
