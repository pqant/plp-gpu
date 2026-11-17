#!/usr/bin/env python3
"""Bit-exact parity diff: two plp --json output (GPU vs CPU).

usage: parity_diff.py GPU.json CPU.json
Each field is compared one-to-one (time_s excluded -- machine-dependent).
placements: item-by-item, sorted; count, first mismatch index and total mismatch
count is reported. Exit 0 iff PARITY PASS.
"""
import json
import sys

FIELDS = ["n_boxes", "volume_cm3", "stability_score", "fallback",
          "n_passes", "seed"]


def main() -> int:
    gpu = json.load(open(sys.argv[1]))
    cpu = json.load(open(sys.argv[2]))
    bad = False
    for k in FIELDS:
        if gpu.get(k) != cpu.get(k):
            bad = True
            print(f"MISMATCH field {k}: gpu={gpu.get(k)!r} cpu={cpu.get(k)!r}")
    gp, cp = gpu["placements"], cpu["placements"]
    if len(gp) != len(cp):
        bad = True
        print(f"MISMATCH placements count: gpu={len(gp)} cpu={len(cp)}")
    else:
        first, n_mm = -1, 0
        for i, (a, b) in enumerate(zip(gp, cp)):
            if a != b:
                n_mm += 1
                if first < 0:
                    first = i
                    print(f"first mismatch placement[{i}]: gpu={a} cpu={b}")
        if n_mm:
            bad = True
            print(f"MISMATCH placements: {n_mm} of {len(cp)} differ "
                  f"(first at {first})")
    for k in sorted(set(gpu) | set(cpu)):
        if k in FIELDS or k in ("placements", "time_s"):
            continue
        if gpu.get(k) != cpu.get(k):
            bad = True
            print(f"MISMATCH unexpected field {k}: gpu={gpu.get(k)!r} "
                  f"cpu={cpu.get(k)!r}")
    print("PARITY:", "PASS" if not bad else "FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
