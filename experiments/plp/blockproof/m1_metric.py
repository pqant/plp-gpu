#!/usr/bin/env python3
"""Compute the Bischoff-Ratcliff (1995) interlocking metric M1 for stored packings.

M1 is the average number of distinct supporting boxes for each box that is not
positioned on the container floor; higher is better (Ramos 2015, Section 2.3,
Tables 2.7/2.8 use this published variant). A refined variant ignores contact
areas smaller than 5% of the supported box's base area; both are reported.

A box s supports box b (bottom face at z_b > 0) when s's top face coincides
with b's bottom face (|s.z + s.dz - b.z| <= EPS) and the axis-aligned
projection of s onto the xy-plane overlaps b's base with positive area
(>= 5% of b's base area for the refined variant).

Placement records are [type_id, x, y, z, dx, dy, dz].

Usage:
    python m1_metric.py --results results_cuda            # block CUDA campaign
    python m1_metric.py --results ../gate34/results/V0    # paper tab:main rows

Output: per-instance table (mean over seeds) with fill %, standard M1 and
refined M1, written as markdown to stdout and --out if given.
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

EPS = 1e-6
REFINED_FLOOR = 0.05  # ignore contacts below 5% of supported box base area


def load_rows(path):
    """Yield (seed, placements) rows from one campaign result file."""
    with open(path) as fh:
        data = json.load(fh)
    for row in data["rows"]:
        yield row["seed"], row["placements"]


def m1_for_placement(placements, refined):
    """Return (m1, n_elevated) for one packing; None if no elevated box."""
    # Group boxes by top-face z to index candidate supporters.
    by_top = defaultdict(list)
    elevated = []
    for p in placements:
        _, x, y, z, dx, dy, dz = p
        by_top[z + dz].append(p)
        if z > EPS:
            elevated.append(p)
    if not elevated:
        return None, 0
    total_supporters = 0
    for b in elevated:
        _, bx, by, bz, bdx, bdy, bdz = b
        base = bdx * bdy
        min_area = REFINED_FLOOR * base if refined else 0.0
        supporters = 0
        # Any box whose top face sits exactly at b's bottom can support it.
        for s in by_top.get(bz, []):
            _, sx, sy, sz, sdx, sdy, sdz = s
            ox = min(bx + bdx, sx + sdx) - max(bx, sx)
            oy = min(by + bdy, sy + sdy) - max(by, sy)
            if ox <= EPS or oy <= EPS:
                continue
            if ox * oy >= min_area - EPS:
                supporters += 1
        total_supporters += supporters
    return total_supporters / len(elevated), len(elevated)


def summarize(paths, label):
    """Aggregate M1 per instance over seeds; return list of dicts."""
    # Group seed rows by instance name (batch file or one file per seed).
    per_instance = defaultdict(lambda: {"m1_std": [], "m1_ref": []})
    for path in sorted(paths):
        name = re.sub(r"_k\d+\.json$|_s\d+\.json$", "", os.path.basename(path))
        with open(path) as fh:
            data = json.load(fh)
        # Batch campaigns wrap rows under "rows"; single-run files are one row.
        rows = data.get("rows", [data])
        for row in rows:
            m_std, _ = m1_for_placement(row["placements"], refined=False)
            m_ref, _ = m1_for_placement(row["placements"], refined=True)
            if m_std is None:
                continue
            per_instance[name]["m1_std"].append(m_std)
            per_instance[name]["m1_ref"].append(m_ref)
    out = []
    for name in sorted(per_instance, key=lambda n: class_of(n) or 0):
        vals = per_instance[name]
        out.append({
            "instance": name,
            "seeds": len(vals["m1_std"]),
            "m1_std": sum(vals["m1_std"]) / len(vals["m1_std"]),
            "m1_ref": sum(vals["m1_ref"]) / len(vals["m1_ref"]),
        })
    return out


def fmt_table(rows, label):
    lines = [f"### {label}", "",
             "| instance | seeds | M1 (standard) | M1 (refined, 5%) |",
             "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['instance']} | {r['seeds']} | "
                     f"{r['m1_std']:.3f} | {r['m1_ref']:.3f} |")
    br17 = [r for r in rows if class_of(r["instance"]) and 1 <= class_of(r["instance"]) <= 7]
    br815 = [r for r in rows if class_of(r["instance"]) and 8 <= class_of(r["instance"]) <= 15]
    if br17:
        lines.append(f"| **mean BR1-7** |  | **{sum(r['m1_std'] for r in br17)/len(br17):.3f}** | "
                     f"**{sum(r['m1_ref'] for r in br17)/len(br17):.3f}** |")
    if br815:
        lines.append(f"| **mean BR8-15** |  | **{sum(r['m1_std'] for r in br815)/len(br815):.3f}** | "
                     f"**{sum(r['m1_ref'] for r in br815)/len(br815):.3f}** |")
    return "\n".join(lines)


def class_of(instance_name):
    m = re.match(r"BR(\d+)_", instance_name)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True,
                    help="directory of campaign result JSON files (BR*_k*.json or BR*_s*.json)")
    ap.add_argument("--label", default=None, help="table caption (defaults to dir name)")
    ap.add_argument("--out", default=None, help="optional markdown output path")
    args = ap.parse_args()

    paths = glob.glob(os.path.join(args.results, "BR*.json"))
    if not paths:
        raise SystemExit(f"no BR*.json files under {args.results}")
    label = args.label or os.path.basename(os.path.normpath(args.results))
    md = fmt_table(summarize(paths, label), label)
    print(md)
    if args.out:
        with open(args.out, "a") as fh:
            fh.write(md + "\n\n")


if __name__ == "__main__":
    main()
