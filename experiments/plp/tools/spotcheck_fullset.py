#!/usr/bin/env python3
"""Turn 12 full-set bit-exact spot check (campaign PRE accuracy gate).

usage: spotcheck_fullset.py [--instances A,B]

Instance prefix FROZEN tools/parity_device.py aynen calisir (K=1 kosebas +
K=16 per-row, each both de --single-pass, 2 config: parity + V0;
comparison = frozen tools/parity_diff.py: all fields + placements).
N=1 fixed -> deterministic bit-exact (time-budget multi-pass cross-comparison
impossible: GPU pass = 16 row job vs CPU pass = 1 row -> same in budget different
stop point -- Ruling, bu session). Single-pass K=16 each on the instance row>0
score writing (alignment the bug's coverage) full exercises.
Exit 0 iff 15/15 instance PARITY DEVICE PASS.
Rapor: <WS>/results/spotcheck_fullset.json + stdout (instance prefix row).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent  # Spark: plp-parity/
PARITY = str(WS / "tools" / "parity_device.py")

INSTANCES = [f"BR{n}_050" for n in range(1, 16)]


def main() -> int:
    raw = sys.argv[1:]
    instances = INSTANCES
    if "--instances" in raw:
        i = raw.index("--instances")
        instances = [x for x in raw[i + 1].split(",") if x]
        del raw[i:i + 2]
    ok = True
    report = {"gate": "tools/parity_device.py per instance (frozen)",
              "configs": ["parity (--eps 0 --no-theta)",
                          "V0 (--eps 0.3 --theta 0.9)"],
              "mode": "--single-pass (N=1 fixed, deterministic)",
              "instances": {}}
    for n, inst in enumerate(instances, 1):
        t0 = time.time()
        p = subprocess.run(
            [sys.executable, PARITY, str(WS / "data" / f"{inst}.txt")],
            capture_output=True, text=True)
        out = p.stdout
        tail = [l for l in out.splitlines() if "corner" in l or
                l.startswith("FAIL") or "PARITY DEVICE" in l]
        good = p.returncode == 0 and "PARITY DEVICE: PASS" in out
        dt = time.time() - t0
        fails = [l for l in out.splitlines() if l.startswith("FAIL")]
        report["instances"][inst] = {"pass": good, "seconds": round(dt, 1),
                                     "detail": tail[-1] if tail else out[-120:],
                                     "fails": fails[:8]}
        print(f"[{n}/{len(instances)}] {inst}: "
              f"{'PASS' if good else 'FAIL'} ({dt:.0f} s)", flush=True)
        for l in fails[:4]:
            print(f"   {l}")
        ok = ok and good
    (WS / "results").mkdir(exist_ok=True)
    (WS / "results" / "spotcheck_fullset.json").write_text(
        json.dumps(report, indent=1))
    print(f"SPOTCHECK FULLSET: {'PASS' if ok else 'FAIL'} "
          f"({len(instances)} instances x 34 comparison)")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        print(f"SPOTCHECK FULLSET FAIL: {e}", file=sys.stderr)
        sys.exit(1)
