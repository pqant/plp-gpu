#!/usr/bin/env python3
"""nsys sqlite -> decode->stability inter-kernel GAP (Turn 10: PDL upper bound).

usage: nsys_gap.py RUN.sqlite
GPU-side kernel intervals (CUPTI_ACTIVITY_KIND_KERNEL, ns time
timestamps; API-ms NOT -- Turn 1 Ruling). In each lockstep pass gap_i =
stability.start[i] - decode.end[i] (the two kernels' pass prefix is launched once,
launched sequentially -> order-based matching is correct). Output: median/p95/max
(the gap's upper bound = the maximum PDL can hide). Also: per-kernel
GPU ms (for the Turn 9/7b comparison).
"""
import sqlite3
import sys


def main() -> int:
    con = sqlite3.connect(sys.argv[1])
    # nsys 2025.3.2 schema: KERNEL.nameId MISSING -> demangledName (StringIds FK).
    rows = con.execute(
        "SELECT s.value, r.start, r.end "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL r "
        "JOIN StringIds s ON s.id = r.demangledName "
        "ORDER BY r.start").fetchall()
    dec = [(s, e) for name, s, e in rows if "decode_device_kernel" in name]
    sta = [(s, e) for name, s, e in rows if "stability_kernel" in name]
    other = [name for name, s, e in rows
             if "decode_device_kernel" not in name and "stability_kernel" not in name]
    n = min(len(dec), len(sta))
    if n == 0:
        print("decode/stability kernel pair not found")
        return 1
    gaps = sorted(sta[i][0] - dec[i][1] for i in range(n))
    med, p95 = gaps[n // 2], gaps[min(int(n * 0.95), n - 1)]
    print(f"kernels: decode={len(dec)} stability={len(sta)} other={other[:4]}"
          f"{'…' if len(other) > 4 else ''}")
    print(f"GAP (stability.start - decode.end), n={n}:")
    print(f"  median={med / 1e3:.2f} us / p95={p95 / 1e3:.2f} us / "
          f"max={gaps[-1] / 1e3:.2f} us / min={gaps[0] / 1e3:.2f} us")
    dm = sum(e - s for s, e in dec) / 1e3 / n
    sm = sum(e - s for s, e in sta) / 1e3 / n
    print(f"GPU ms/pass: decode={dm:.3f} / stability={sm:.3f} "
          f"(total={dm + sm:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
