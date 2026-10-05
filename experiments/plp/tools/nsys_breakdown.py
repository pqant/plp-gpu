#!/usr/bin/env python3
"""nsys sqlite -> per-pass breakdown (Phase 2 methodology, spec  section 3).

usage: nsys_breakdown.py RUN.sqlite N_PASSES
CUPTI time timestamps NANOSECOND. nsys 2025.3.2 schema:
- RUNTIME API names VERSIONED (cudaLaunchKernel_v7000 etc.) -> _vNNNN suffix stripped.
- MEMCPY the kind HOST=0 / DEVICE=2 -> H2D = srcKind 0 -> dstKind 2, D2H = 2 -> 0.
"""
import re
import sqlite3
import sys


def main() -> int:
    con = sqlite3.connect(sys.argv[1])
    n = int(sys.argv[2])
    api = con.execute(
        "SELECT s.value, COUNT(*), SUM(r.end - r.start) "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
        "JOIN StringIds s ON s.id = r.nameId GROUP BY s.value").fetchall()
    per = {}
    for name, cnt, us in api:
        base = re.sub(r"_v\d+$", "", name)  # cudaLaunchKernel_v7000 -> cudaLaunchKernel
        c0, m0 = per.get(base, (0, 0.0))
        per[base] = (c0 + cnt, m0 + (us or 0) / 1e6)
    ker = con.execute(
        "SELECT COUNT(*), SUM(end - start) FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ).fetchone()

    def mc(src, dst):
        r = con.execute(
            "SELECT COUNT(*), SUM(bytes), SUM(end - start) "
            "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE srcKind = ? AND dstKind = ?",
            (src, dst)).fetchone()
        return r[0], (r[1] or 0), (r[2] or 0) / 1e6

    h2d = mc(0, 2)  # HOST(0) -> DEVICE(2)
    d2h = mc(2, 0)  # DEVICE(2) -> HOST(0)
    print(f"NSYS per-pass (N={n}):")
    for name in ("cudaLaunchKernel", "cudaDeviceSynchronize",
                 "cudaStreamSynchronize", "cudaMemcpy", "cudaMemcpyAsync",
                 "cudaMalloc", "cudaFree"):
        cnt, ms = per.get(name, (0, 0.0))
        print(f"  {name}: count/pass={cnt / n:.2f} api_ms/pass={ms / n:.3f}")
    print(f"  kernel: ms/pass={(ker[1] or 0) / 1e6 / n:.3f} (count={ker[0]})")
    print(f"  h2d: count={h2d[0]} bytes={h2d[1]} ms/pass={h2d[2] / n:.3f}")
    print(f"  d2h: count={d2h[0]} bytes={d2h[1]} ms/pass={d2h[2] / n:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
