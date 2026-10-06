#!/usr/bin/env python3
"""2a batch bit-exact verification (Opsiyon A corner-case + per-row), spec  section 7.

usage: parity_batch.py [instance] [--K 8]

1. Kosebas K=1 (each two config): batch rows[0] (seed 0) vs CPU oracle
   --seed 0. K=1, frozen path with one-to-one must be.
2. Per-row K (each two config): batch row k (seed 0+k) vs CPU oracle
   --seed k. Opsiyon A: row k = seed k with standalone run.
Configs: parity (--single-pass --eps 0 --no-theta) and
V0 (--single-pass --eps 0.3 --theta 0.9). Multi-pass = same per-pass
logic + rng continuation -> by induction closed.
Field/placement comparison frozen tools/parity_diff.py with is done.
Exit 0 iff PARITY BATCH PASS.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
CPU = str(WS / "gpu" / "plp_gpu")
GPU = str(WS / "gpu" / "plp_gpu_cuda")
DIFF = str(WS / "tools" / "parity_diff.py")

CONFIGS = [
    ("parity", ["--eps", "0", "--no-theta"]),
    ("V0", ["--eps", "0.3", "--theta", "0.9"]),
]


def run_cmd(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode}: {' '.join(cmd)}\n{p.stderr[-400:]}")
    return p.stdout


def single_cpu(inst, seed, cfg):
    return json.loads(run_cmd(
        [CPU, inst, "--seed", str(seed), "--single-pass", "--json"]
        + cfg).splitlines()[0])


def batch_rows(inst, K, cfg):
    out = run_cmd([GPU, inst, "--batch", str(K), "--seed", "0",
                   "--single-pass", "--json"] + cfg)
    return json.loads(out.splitlines()[0])["rows"]


def diff(name, a, b, tmp):
    fa, fb = tmp / (name + ".a.json"), tmp / (name + ".b.json")
    fa.write_text(json.dumps(a))
    fb.write_text(json.dumps(b))
    p = subprocess.run([sys.executable, DIFF, str(fa), str(fb)],
                       capture_output=True, text=True)
    return p.returncode == 0, p.stdout.strip()


def main() -> int:
    raw = sys.argv[1:]
    K = 8
    if "--K" in raw:
        i = raw.index("--K")
        K = int(raw[i + 1])
        del raw[i:i + 2]
    args = [a for a in raw if not a.startswith("--")]
    inst = args[0] if args else str(WS / "data" / "BR3_050.txt")
    ok = True
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for cname, cfg in CONFIGS:
            rows = batch_rows(inst, 1, cfg)
            good, out = diff(f"k1-{cname}", rows[0], single_cpu(inst, 0, cfg), tmp)
            print(f"{'PASS' if good else 'FAIL'} corner K=1 [{cname}]: "
                  f"batch rows[0] vs CPU seed 0")
            if out:
                print("   " + out.replace("\n", "\n   "))
            ok = ok and good
            rows = batch_rows(inst, K, cfg)
            for k in range(K):
                good, out = diff(f"k{k}-{cname}", rows[k],
                                 single_cpu(inst, k, cfg), tmp)
                print(f"{'PASS' if good else 'FAIL'} row {k}/{K} [{cname}]: "
                      f"batch row k vs CPU seed {k}")
                if out:
                    print("   " + out.replace("\n", "\n   "))
                ok = ok and good
    print("PARITY BATCH:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        print(f"PARITY BATCH FAIL: {e}", file=sys.stderr)
        sys.exit(1)
