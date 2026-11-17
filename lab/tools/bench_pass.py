#!/usr/bin/env python3
"""Per-pass warm benchmark -- two-point init-cancelling method (spec  section 8).

c_ms = (t_long - t_short) * 1000 / (n_long - n_short)

With the same seed (0) and V0 config: two RUNS at --time 5 and --time 15. The first
n_short passes are one-to-one identical under the same conditions (deterministic seed)
-> the difference fully cancels the process startup + CUDA init + buffer growth phase.
c_ms = mean of passes n_short+1..n_long (warm region).

5 reps; the (S,L)/(L,S) order reverses from rep to rep (contention drift cancellation);
nvidia-smi utilization snapshot before each rep (shared_service OPEN fixed condition,
decision 2026-10-05). Single reps are never reported: SUMMARY = median.

usage: bench_pass.py [instance] [reps] [--bin PATH] [--out DIR]
  defaults: data/BR3_050.txt, 5, gpu/plp_gpu_cuda, results/ (workspace-relative)
Writes <out>/bench_<ts>/rep<i>.json + summary.json.
rc != 0: binary rc != 0, broken/empty JSON, n_long - n_short < 200.
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent  # Spark: plp-parity/


def per_pass_c_ms(s: dict, l: dict) -> float:
    ns, nl = s["n_passes"], l["n_passes"]
    if nl - ns < 200:
        raise ValueError(f"n delta too small: short={ns} long={nl} (<200)")
    return (l["time_s"] - s["time_s"]) * 1000.0 / (nl - ns)


def run_once(bin_path: str, instance: str, t: float) -> dict:
    p = subprocess.run(
        [bin_path, instance, "--seed", "0", "--eps", "0.3", "--theta", "0.9",
         "--time", str(t), "--json"],
        capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"binary rc={p.returncode}: {p.stderr[-400:]}")
    return json.loads(p.stdout)  # broken/empty -> json.JSONDecodeError (ValueError subclass)


def gpu_util() -> str:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        return "n/a"  # nvidia-smi missing (lokal Mac) -- snapshot "n/a", rc is not affected
    return p.stdout.strip().replace(" ", "") if p.returncode == 0 else "n/a"


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    def opt(flag, default):
        return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default

    instance = args[0] if len(args) > 0 else str(WS / "data" / "BR3_050.txt")
    reps = int(args[1]) if len(args) > 1 else 5
    bin_path = opt("--bin", str(WS / "gpu" / "plp_gpu_cuda"))
    out_root = Path(opt("--out", str(WS / "results")))
    tag = time.strftime("%Y%m%d_%H%M%S")
    out = out_root / f"bench_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    cs = []
    for i in range(1, reps + 1):
        order = (5, 15) if i % 2 == 1 else (15, 5)
        runs = {t: run_once(bin_path, instance, t) for t in order}
        util = gpu_util()
        c = per_pass_c_ms(runs[5], runs[15])
        rep = {"rep": i, "c_ms": round(c, 3), "n_short": runs[5]["n_passes"],
               "n_long": runs[15]["n_passes"], "gpu_util": util,
               "order": "S,L" if order == (5, 15) else "L,S"}
        (out / f"rep{i}.json").write_text(json.dumps(rep))
        cs.append(c)
        print(f"REP {i}: c_ms={c:.3f} n={rep['n_short']}->{rep['n_long']} "
              f"util={util}")
    summary = {"instance": instance, "reps": reps,
               "median_ms": round(statistics.median(cs), 3),
               "mean_ms": round(statistics.fmean(cs), 3),
               "std_ms": round(statistics.stdev(cs), 3) if len(cs) > 1 else 0.0,
               "per_rep": [round(c, 3) for c in cs], "results_dir": str(out)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"BENCH SUMMARY: median_ms={summary['median_ms']} "
          f"mean_ms={summary['mean_ms']} std_ms={summary['std_ms']} "
          f"(n={reps}, {instance})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        print(f"BENCH FAIL: {e}", file=sys.stderr)
        sys.exit(1)
