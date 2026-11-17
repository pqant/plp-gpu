#!/usr/bin/env python3
"""BUDGET 1 paired report (Task 3, cp-212, MOOPILOT_BRIEF.md follow-up).

Paired comparison of the tlimit-1200 budget wave (results_budget/CLS/
fFLOOR-t1200) against the frozen tlimit-600 cell (results_moop/CLS/
fFLOOR) on the SAME instance names. Answers the budget-truncation
question: if doubling the search budget closes the fill gap vs
BGM2003, the deficit is truncation (bl1 cap observed in logs); if not,
it is structural and the fix lives in the engine levers (Task 4).

Read-only. Prints one markdown table: 20 paired instance rows plus a
MEAN row. Frozen helpers (fill formula, C3 predicate) are imported from
aggregate_moo_pilot.py so both reports measure identically.

Usage: aggregate_moo_budget.py [CLASS] [FLOOR]   (defaults BR5 1.3)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_moo_pilot import load_cell  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cls = sys.argv[1] if len(sys.argv) > 1 else "BR5"
    floor = sys.argv[2] if len(sys.argv) > 2 else "1.3"
    d600 = load_cell(os.path.join(HERE, "results_moop", cls, f"f{floor}"))
    d1200 = load_cell(os.path.join(HERE, "results_budget", cls, f"f{floor}-t1200"))
    names = sorted(set(d600) & set(d1200))
    print(f"BUDGET paired {cls} f{floor}: n600={len(d600)} n1200={len(d1200)} "
          f"paired={len(names)}")
    if not names:
        print("(no paired instances yet - wave still running)")
        return 0
    print("| Instance | fill@600 | fill@1200 | d_fill | M1@600 | M1@1200 | "
          "M2@600 | M2@1200 | C3@600 | C3@1200 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    f6 = m1_6 = m2_6 = f12 = m1_12 = m2_12 = 0.0
    c3_6 = c3_12 = 0
    wins = 0
    for n in names:
        a = d600[n]
        b = d1200[n]
        dd = b[0] - a[0]
        wins += 1 if dd > 0 else 0
        f6 += a[0]; m1_6 += a[1]; m2_6 += a[2]
        f12 += b[0]; m1_12 += b[1]; m2_12 += b[2]
        c3_6 += a[3]; c3_12 += b[3]
        print(f"| {n} | {a[0]:.2f} | {b[0]:.2f} | {dd:+.2f} | {a[1]:.3f} | "
              f"{b[1]:.3f} | {a[2]:.2f} | {b[2]:.2f} | {a[3]} | {b[3]} |")
    k = len(names)
    print(f"| **MEAN (n={k})** | **{f6/k:.3f}** | **{f12/k:.3f}** | "
          f"**{(f12-f6)/k:+.3f}** | **{m1_6/k:.3f}** | **{m1_12/k:.3f}** | "
          f"**{m2_6/k:.2f}** | **{m2_12/k:.2f}** | **{c3_6}** | **{c3_12}** |")
    print(f"instance-wins@1200: {wins}/{k}")
    print("legend: fill=cabinet volume fill % (high good); M1=standard "
          "metric (high good, WIN gate >=1.14); M2=Secondary (low good); "
          "C3=overhang violation count (0 must be); Deltafill=1200s minus 600s "
          "(same instance); instance-wins=count of instances the 1200s run filled better "
          "instance count.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
