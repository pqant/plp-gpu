#!/usr/bin/env python3
"""Append one ledger line per completed pilot cell instance (cp-204,
MOOPILOT_BRIEF.md).

Usage: moo_line.py INSTANCE_TXT_PATH RESULT_JSON CLASS FLOOR NAME LEDGER

fill = 100 * volume_cm3 / (L*W*H) via m1_metric.read_container (instance
file line 3), identical formula to br27_line.py. Running cell means
(same class + same floor + same first-20 instance pool) are recomputed
over completed cell JSONs so the streaming line is self-contained.
One tab-separated line:

    ts  class  floor  instance  fill  m1  m2  time_s  cell_n  mean_fill  mean_m1
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                  # Spark flat mirror
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "blockproof"))  # local repo
from m1_metric import read_container  # noqa: E402


def stats_for_dir(cdir, inst_dir):
    fills, m1s = [], []
    for p in sorted(glob.glob(os.path.join(cdir, "*.json"))):
        try:
            if os.path.getsize(p) < 2:
                continue
            dd = json.load(open(p))
            r = (dd.get("rows") or [dd])[0]
            if "volume_cm3" not in r:
                continue
            name = os.path.basename(p)[:-5]
            dims = read_container(name, [inst_dir])
            if dims is None:
                continue
            fills.append(100.0 * r["volume_cm3"] / (dims[0] * dims[1] * dims[2]))
            m1s.append(r.get("m1", 0.0))
        except Exception:
            continue
    return fills, m1s


def main():
    f, out, cls, floor, name, ledger = sys.argv[1:7]
    inst_dir = os.path.dirname(f)
    dims = read_container(name, [inst_dir])
    if dims is None:
        print(f"!! container not found for {name}", file=sys.stderr)
        return 1
    d = json.load(open(out))
    r = (d.get("rows") or [d])[0]
    if "volume_cm3" not in r:
        print(f"!! no volume_cm3 in {out}", file=sys.stderr)
        return 1
    fill = 100.0 * r["volume_cm3"] / (dims[0] * dims[1] * dims[2])
    fills, m1s = stats_for_dir(os.path.dirname(out), inst_dir)
    n = len(fills)
    mf = sum(fills) / n if n else 0.0
    mm = sum(m1s) / n if n else 0.0
    line = "\t".join([
        time.strftime("%F %T"), cls, str(floor), name,
        f"{fill:.3f}", f"{r.get('m1', 0.0):.3f}", f"{r.get('m2', 0.0):.3f}",
        f"{r.get('time_s', 0.0):.1f}", str(n), f"{mf:.3f}", f"{mm:.3f}",
    ]) + "\n"
    with open(ledger, "a") as fh:
        fh.write(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
