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


def m2_for_placement(placements, cx, cy, cz):
    """Return the M2 metric (Bischoff & Ratcliff 1995): percentage of boxes
    that do NOT have at least three of their four lateral sides in contact
    with another box or with a container wall. Smaller is better."""
    # Index candidate neighbours by the plane coordinate their face sits on,
    # so each side check scans only planelike candidates (integer coords make
    # exact-key dict lookups sufficient).
    from collections import defaultdict
    by_x0 = defaultdict(list)   # boxes keyed by their x (touch b's -x side)
    by_x1 = defaultdict(list)   # boxes keyed by x+dx (touch b's +x side)
    by_y0 = defaultdict(list)
    by_y1 = defaultdict(list)
    for p in placements:
        _, x, y, z, dx, dy, dz = p
        by_x0[x].append(p)
        by_x1[x + dx].append(p)
        by_y0[y].append(p)
        by_y1[y + dy].append(p)
    bad = 0
    for b in placements:
        _, x, y, z, dx, dy, dz = b
        contacts = 0
        # Walls close the sides flush with the container boundary.
        if x <= EPS:
            contacts += 1
        if y <= EPS:
            contacts += 1
        if x + dx >= cx - EPS:
            contacts += 1
        if y + dy >= cy - EPS:
            contacts += 1
        # Box-to-box lateral contact: shared face plane + positive contact area.
        if contacts < 3:
            for o in by_x1.get(x, []):          # o's +x face on b's -x side
                _, ox, oy, oz, odx, ody, odz = o
                if abs(ox + odx - x) <= EPS and _overlap(y, y + dy, oy, oy + ody) > EPS \
                   and _overlap(z, z + dz, oz, oz + odz) > EPS:
                    contacts += 1
                    break
        if contacts < 3:
            for o in by_x0.get(x + dx, []):     # o's -x face on b's +x side
                _, ox, oy, oz, odx, ody, odz = o
                if abs(ox - (x + dx)) <= EPS and _overlap(y, y + dy, oy, oy + ody) > EPS \
                   and _overlap(z, z + dz, oz, oz + odz) > EPS:
                    contacts += 1
                    break
        if contacts < 3:
            for o in by_y1.get(y, []):
                _, ox, oy, oz, odx, ody, odz = o
                if abs(oy + ody - y) <= EPS and _overlap(x, x + dx, ox, ox + odx) > EPS \
                   and _overlap(z, z + dz, oz, oz + odz) > EPS:
                    contacts += 1
                    break
        if contacts < 3:
            for o in by_y0.get(y + dy, []):
                _, ox, oy, oz, odx, ody, odz = o
                if abs(oy - (y + dy)) <= EPS and _overlap(x, x + dx, ox, ox + odx) > EPS \
                   and _overlap(z, z + dz, oz, oz + odz) > EPS:
                    contacts += 1
                    break
        if contacts < 3:
            bad += 1
    return 100.0 * bad / len(placements) if placements else None


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def read_container(name, instance_dirs):
    """Container dimensions from the instance file matching an instance name
    like 'BR1_001' (file BR1_001.txt, line 3)."""
    for d in instance_dirs:
        p = os.path.join(d, f"{name}.txt")
        if os.path.exists(p):
            with open(p) as fh:
                fh.readline()
                fh.readline()
                dims = fh.readline().split()
            return float(dims[0]), float(dims[1]), float(dims[2])
    return None


def summarize(paths, label, instance_dirs=None):
    """Aggregate M1 per instance over seeds; return list of dicts."""
    # Group seed rows by instance name (batch file or one file per seed).
    per_instance = defaultdict(lambda: {"m1_std": [], "m1_ref": [], "m2": []})
    for path in sorted(paths):
        name = re.sub(r"(_k\d+|_s\d+)?\.json$", "", os.path.basename(path))
        with open(path) as fh:
            data = json.load(fh)
        cont = read_container(name, instance_dirs) if instance_dirs else None
        # Batch campaigns wrap rows under "rows"; single-run files are one row.
        rows = data.get("rows", [data])
        for row in rows:
            m_std, _ = m1_for_placement(row["placements"], refined=False)
            m_ref, _ = m1_for_placement(row["placements"], refined=True)
            if m_std is None:
                continue
            per_instance[name]["m1_std"].append(m_std)
            per_instance[name]["m1_ref"].append(m_ref)
            if cont:
                per_instance[name]["m2"].append(
                    m2_for_placement(row["placements"], *cont))
    out = []
    for name in sorted(per_instance, key=lambda n: class_of(n) or 0):
        vals = per_instance[name]
        out.append({
            "instance": name,
            "seeds": len(vals["m1_std"]),
            "m1_std": sum(vals["m1_std"]) / len(vals["m1_std"]),
            "m1_ref": sum(vals["m1_ref"]) / len(vals["m1_ref"]),
            "m2": (sum(vals["m2"]) / len(vals["m2"])) if vals["m2"] else None,
        })
    return out


def fmt_table(rows, label):
    has_m2 = any(r.get("m2") is not None for r in rows)
    header = ("| instance | seeds | M1 (standard) | M1 (refined, 5%) | M2 (%, lower better) |"
              if has_m2 else "| instance | seeds | M1 (standard) | M1 (refined, 5%) |")
    sep = "|---|---|---|---|---|" if has_m2 else "|---|---|---|---|"
    lines = [f"### {label}", "", header, sep]
    for r in rows:
        base = f"| {r['instance']} | {r['seeds']} | {r['m1_std']:.3f} | {r['m1_ref']:.3f}"
        lines.append(base + (f" | {r['m2']:.1f} |" if has_m2 else " |"))
    br17 = [r for r in rows if class_of(r["instance"]) and 1 <= class_of(r["instance"]) <= 7]
    br815 = [r for r in rows if class_of(r["instance"]) and 8 <= class_of(r["instance"]) <= 15]
    def row_mean(sub, key):
        vals = [r[key] for r in sub if r.get(key) is not None]
        return f"{sum(vals)/len(vals):.3f}" if vals and key != "m2" else (
            f"{sum(vals)/len(vals):.1f}" if vals else "-")
    if br17:
        m2c = f" | **{row_mean(br17, 'm2')}** |" if has_m2 else " |"
        lines.append(f"| **mean BR1-7** |  | **{row_mean(br17, 'm1_std')}** | "
                     f"**{row_mean(br17, 'm1_ref')}**{m2c}")
    if br815:
        m2c = f" | **{row_mean(br815, 'm2')}** |" if has_m2 else " |"
        lines.append(f"| **mean BR8-15** |  | **{row_mean(br815, 'm1_std')}** | "
                     f"**{row_mean(br815, 'm1_ref')}**{m2c}")
    return "\n".join(lines)


def class_of(instance_name):
    m = re.match(r"BR(\d+)_", instance_name)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True,
                    help="directory of campaign result JSON files (BR*_k*.json or BR*_s*.json)")
    ap.add_argument("--label", default=None, help="table caption (defaults to dir name)")
    ap.add_argument("--instances-dir", action="append", default=None,
                    help="directory with BR*.txt instance files (enables M2); repeatable")
    ap.add_argument("--out", default=None, help="optional markdown output path")
    args = ap.parse_args()

    paths = glob.glob(os.path.join(args.results, "BR*.json"))
    if not paths:
        raise SystemExit(f"no BR*.json files under {args.results}")
    label = args.label or os.path.basename(os.path.normpath(args.results))
    md = fmt_table(summarize(paths, label, args.instances_dir), label)
    print(md)
    if args.out:
        with open(args.out, "a") as fh:
            fh.write(md + "\n\n")


if __name__ == "__main__":
    main()
