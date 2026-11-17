#!/usr/bin/env python3
"""Support-ratio (FSR) guarantee report for the md5-locked CUDA campaign.

Offline analysis only (no binary): recomputes, for every final packing stored
in results_cuda/ (1500 instances x 12 seeds), the support ratio of each
elevated box using the SAME C3 predicate the decoder enforces
(plp_common.hpp check_feasible_one): support area = sum of axis-aligned xy
overlaps with boxes whose top face coincides with the box bottom; the decoder
requires ratio >= TAU = 0.5 for every elevated box.

Output (markdown, stdout and --out): per-class table with the min and mean
support ratio over packings, the fraction of floor boxes, and a violation
count (elevated boxes whose ratio falls below TAU). The violation column is
the measured evidence for the paper's uniqueness claim: the FSR bound holds
on every packing the GPU decoder emitted. Reporting only, no gate.

Usage:
    packages/paper-forge/.venv/bin/python fsr_report.py [--results results_cuda] [--out FSR_REPORT.md]
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

TAU = 0.5  # compile-time C3 support-ratio bound in plp_common.hpp


def support_ratios(placements):
    """Yield (is_floor, ratio) per box. For floor boxes ratio is None.

    Mirrors check_feasible_one C3: supporters are boxes with top face at the
    box bottom, overlap area summed over positive xy intersections. Integer
    coordinates -> exact comparisons, no epsilon needed.
    """
    by_top = defaultdict(list)
    for p in placements:
        _, x, y, z, dx, dy, dz = p
        by_top[z + dz].append((x, y, dx, dy))
    out = []
    for p in placements:
        _, x, y, z, dx, dy, dz = p
        if z == 0:
            out.append((True, None))
            continue
        s = 0
        for sx, sy, sdx, sdy in by_top.get(z, ()):
            ox = min(x + dx, sx + sdx) - max(x, sx)
            if ox <= 0:
                continue
            oy = min(y + dy, sy + sdy) - max(y, sy)
            if oy > 0:
                s += ox * oy
        out.append((False, s / (dx * dy)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.results, "BR*.json")))
    # class -> [packings, boxes, floor_boxes, elevated_boxes,
    #           violations, min_ratio_over_packings, sum of per-packing means, packings_with_elevated]
    agg = defaultdict(lambda: [0, 0, 0, 0, 0, float("inf"), 0.0, 0])
    n_files = 0
    for path in files:
        name = os.path.basename(path)
        # canonical BR<class>_<inst>.json (device-12 batch) or per-seed
        # fallback BR<class>_<inst>_s<k>.json (single-run object)
        m = re.match(r"BR(\d+)_\d+(_s\d+)?\.json$", name)
        if not m:
            continue
        cls = int(m.group(1))
        with open(path) as fh:
            data = json.load(fh)
        n_files += 1
        rows = data.get("rows", [data])
        for row in rows:
            placements = row["placements"]
            if not placements:
                continue
            stats = support_ratios(placements)
            a = agg[cls]
            a[0] += 1
            ratios = []
            for is_floor, r in stats:
                a[1] += 1
                if is_floor:
                    a[2] += 1
                else:
                    a[3] += 1
                    if r < TAU:
                        a[4] += 1
                    ratios.append(r)
            if ratios:
                a[5] = min(a[5], min(ratios))
                a[6] += sum(ratios) / len(ratios)
                a[7] += 1

    lines = []
    lines.append("# FSR support-ratio report (md5-locked CUDA campaign)")
    lines.append("")
    lines.append(f"Source: `{args.results}/` -- {n_files} instance files, "
                 f"C3 predicate per plp_common.hpp (TAU = {TAU}).")
    lines.append("")
    lines.append("| class | packings | boxes | floor % | elevated | min ratio | mean ratio | C3 violations |")
    lines.append("|---|---|---|---|---|---|---|---|")
    tot = [0, 0, 0, 0, 0, float("inf"), 0.0, 0]
    for cls in sorted(agg):
        a = agg[cls]
        for i in range(4):
            tot[i] += a[i]
        tot[5] = min(tot[5], a[5])
        tot[6] += a[6]
        tot[7] += a[7]
        floor_pct = 100.0 * a[2] / a[1] if a[1] else 0.0
        minr = a[5] if a[7] else float("nan")
        meanr = a[6] / a[7] if a[7] else float("nan")
        lines.append(f"| BR{cls} | {a[0]} | {a[1]} | {floor_pct:.1f} | {a[3]} | "
                     f"{minr:.4f} | {meanr:.4f} | {a[4]} |")
    floor_pct = 100.0 * tot[2] / tot[1] if tot[1] else 0.0
    meanr = tot[6] / tot[7] if tot[7] else float("nan")
    lines.append(f"| **ALL** | {tot[0]} | {tot[1]} | {floor_pct:.1f} | {tot[3]} | "
                 f"{tot[5]:.4f} | {meanr:.4f} | {tot[4]} |")
    lines.append("")
    verdict = "PASS" if tot[4] == 0 else "FAIL"
    lines.append(f"**C3 guarantee check: {verdict}** -- {tot[4]} elevated boxes out of "
                 f"{tot[3]} below the TAU = {TAU} support-ratio bound across {tot[0]} packings.")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
