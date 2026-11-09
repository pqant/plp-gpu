#!/usr/bin/env python3
"""Aggregate the BR2-7 stack campaign vs published peers (cp-201, BR27_BRIEF.md).

Per class BR2..BR7: n, mean fill, mean m1, mean m2, C3 violations (frozen
select_go4.c3_violations predicate, TAU = 0.5), and the class-matched
published peer cells from the committed Ramos 2015 scan
(corpus_scan_2026-11-08/pb_class_table.json, refs/ramos2015.txt Tables
2.7/2.8 verbatim). Prints ONE markdown table with every peer row side by
side (single-table rule) plus the measured delta vs the class-matched HBal
row. Usage: python aggregate_br27.py [RESULTS_DIR]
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
PEERS = ("HBal", "HBR", "GAGB", "HE", "HB_BGM2003", "GRASP_MO")
INST_DIR = os.path.join(PLP, "data", "instances_full")


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_br27")
    hdr = ["Class", "n", "OStack fill", "OStack M1", "OStack M2", "C3"]
    for k in PEERS:
        hdr += [f"{k} fill", f"{k} M1"]
    hdr += ["d_fill(HBal)", "d_M1(HBal)"]
    lines = ["| " + " | ".join(hdr) + " |",
             "|" + "---|" * len(hdr)]
    for ci in range(2, 8):
        cls = f"BR{ci}"
        files = sorted(glob.glob(os.path.join(res, cls, "*.json")))
        fills, m1s, m2s, c3 = [], [], [], 0
        for p in files:
            # In-flight instances exist as 0-byte placeholders while the
            # binary writes them (POOL workers); skip until complete JSON.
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
                print(f"!! partial json (retry next pull): {name}",
                      file=sys.stderr)
                continue
            r = (dd.get("rows") or [dd])[0]
            if "volume_cm3" not in r:
                continue
            fills.append(100.0 * r["volume_cm3"] / (dims[0] * dims[1] * dims[2]))
            m1s.append(r.get("m1", 0.0))
            m2s.append(r.get("m2", 0.0))
            c3 += c3_violations(dd["placements"])
        idx = ci - 1
        row = [cls, str(len(fills))]
        if fills:
            mf, mm, mn = (sum(fills) / len(fills), sum(m1s) / len(m1s),
                          sum(m2s) / len(m2s))
            row += [f"{mf:.3f}", f"{mm:.3f}", f"{mn:.3f}", str(c3)]
        else:
            row += ["-", "-", "-", "-"]
        hb_f = hb_m = None
        for k in PEERS:
            fv = PB["fill"][k][idx] if k in PB["fill"] else "-"
            mv = PB["M1"][k][idx] if k in PB.get("M1", {}) else "-"
            row += [str(fv), str(mv)]
            if k == "HBal":
                hb_f, hb_m = fv, mv
        if fills and hb_f not in (None, "-") and hb_m not in (None, "-"):
            row += [f"{mf - float(hb_f):+.2f}", f"{mm - float(hb_m):+.3f}"]
        else:
            row += ["-", "-"]
        lines.append("| " + " | ".join(row) + " |")
    print("\n".join(lines))
    print(f"\npeers source: committed Ramos 2015 Tables 2.7/2.8 scan "
          f"(asof {PB.get('asof')}); C3 = frozen select_go4 predicate "
          f"(TAU=0.5); OStack = this campaign (frozen champion config).")


if __name__ == "__main__":
    main()
