#!/usr/bin/env python3
"""2b device-driven decode throughput benchmark (latency axis, Turn 6).

New file, frozen within the bound (maintainer decision 2026-10-06); the frozen
tools/bench_pass_batch.py UNCHANGED. Same method as bench_pass_batch.py:
two-point init-cancelling (t=5 vs t=15, deterministic seeds),
5 reps, median, (S,L)/(L,S) order return, nvidia-smi snapshot before each rep.

K lockstep pass = all K rows at once (persistent state on the device).
Metrics:
  per_row_ms     = (t_long - t_short) * 1000 / (n_long - n_short) / K
  throughput     = K * (n_long - n_short) / (t_long - t_short)   (row-pass/s)
  speedup_vs_seq = K * per_row_ms(K=1) / ((t_long - t_short))
                   -- K=1 measured in the same rep as the device run (same
                   session, same contention window). K=1 = check
                   (device driver's K=1 overhead + within-session base).

usage: bench_device.py [instance] [reps] [--K 1,16] [--bin PATH] [--out DIR]
  defaults: data/BR3_050.txt, 5, "1,16", gpu/plp_gpu_cuda, results/
Writes <out>/benchdevice_<ts>/rep<i>_k<K>.json + summary.json.
rc != 0: binary rc != 0, broken/empty JSON, n_long - n_short < 200.
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent  # Spark: plp-parity/


def delta(s: dict, l: dict) -> tuple:
    ns, nl = s["n_passes"], l["n_passes"]
    if nl - ns < 200:
        raise ValueError(f"n delta too small: short={ns} long={nl} (<200)")
    return ns, nl


def run_once(bin_path: str, instance: str, t: float, k: int) -> dict:
    p = subprocess.run(
        [bin_path, instance, "--seed", "0", "--eps", "0.3", "--theta", "0.9",
         "--time", str(t), "--device", str(k), "--json"],
        capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"binary rc={p.returncode}: {p.stderr[-400:]}")
    return json.loads(p.stdout)


def gpu_util() -> str:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        return "n/a"  # nvidia-smi missing (lokal Mac) -- snapshot "n/a", rc is not affected
    return p.stdout.strip().replace(" ", "") if p.returncode == 0 else "n/a"


def main() -> int:
    # --flag <value> pairs upfront filter (otherwise value is misparsed as positional arg)
    raw = sys.argv[1:]
    vals = {}
    while "--K" in raw or "--bin" in raw or "--out" in raw:
        for flag in ("--K", "--bin", "--out"):
            if flag in raw:
                i = raw.index(flag)
                vals[flag] = raw[i + 1]
                del raw[i:i + 2]
    args = [a for a in raw if not a.startswith("--")]

    def opt(flag, default):
        return vals.get(flag, default)

    Ks = sorted(int(x) for x in opt("--K", "1,16").split(","))
    instance = args[0] if len(args) > 0 else str(WS / "data" / "BR3_050.txt")
    reps = int(args[1]) if len(args) > 1 else 5
    bin_path = opt("--bin", str(WS / "gpu" / "plp_gpu_cuda"))
    out_root = Path(opt("--out", str(WS / "results")))
    tag = time.strftime("%Y%m%d_%H%M%S")
    out = out_root / f"benchdevice_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    per_k_ms, per_k_thr, per_k_sp = {}, {}, {}
    for k in Ks:
        per_k_ms[k], per_k_thr[k], per_k_sp[k] = [], [], []
    for i in range(1, reps + 1):
        fwd = (i % 2 == 1)
        # K=1 always FIRST: speedup_vs_seq of the same rep.
        rest = [k for k in (Ks if fwd else Ks[::-1]) if k != 1]
        k1_pair = None
        for k in ([1] if 1 in Ks else []) + rest:
            runs = {t: run_once(bin_path, instance, t, k)
                    for t in ((5, 15) if fwd else (15, 5))}
            util = gpu_util()
            s, l = runs[5], runs[15]
            ns, nl = delta(s, l)
            dms = (l["time_s"] - s["time_s"]) * 1000.0 / (nl - ns)
            c = dms / k                    # per-row per-pass ms
            thr = k * (nl - ns) / (l["time_s"] - s["time_s"])
            rep = {"rep": i, "K": k, "per_row_ms": round(c, 3),
                   "throughput": round(thr, 1), "n_short": ns, "n_long": nl,
                   "gpu_util": util, "order": "S,L" if fwd else "L,S"}
            if k == 1:
                k1_pair = (s, l)
            elif k1_pair is not None:
                bs, bl = k1_pair
                k1_ms = (bl["time_s"] - bs["time_s"]) * 1000.0 \
                        / (bl["n_passes"] - bs["n_passes"])
                rep["speedup_vs_seq"] = round(k * k1_ms / dms, 3)
            (out / f"rep{i}_k{k}.json").write_text(json.dumps(rep))
            per_k_ms[k].append(c)
            per_k_thr[k].append(thr)
            if "speedup_vs_seq" in rep:
                per_k_sp[k].append(rep["speedup_vs_seq"])
            line = (f"REP {i} K={k}: per_row_ms={c:.3f} thr={thr:.0f}/s "
                    f"n={ns}->{nl} util={util}")
            if "speedup_vs_seq" in rep:
                line += f" speedup_vs_seq={rep['speedup_vs_seq']}"
            print(line)
    summary = {"instance": instance, "reps": reps, "Ks": Ks, "per_K": {},
               "results_dir": str(out)}
    for k in Ks:
        entry = {"per_row_ms_median": round(statistics.median(per_k_ms[k]), 3),
                 "per_row_ms_std": round(statistics.stdev(per_k_ms[k]), 3)
                 if len(per_k_ms[k]) > 1 else 0.0,
                 "throughput_median": round(statistics.median(per_k_thr[k]), 1)}
        if per_k_sp[k]:
            entry["speedup_vs_seq_median"] = round(statistics.median(per_k_sp[k]), 3)
        summary["per_K"][str(k)] = entry
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = [f"BENCH-DEVICE SUMMARY (median of {reps} reps):"]
    for k in Ks:
        e = summary["per_K"][str(k)]
        line = (f"  K={k}: per_row_ms={e['per_row_ms_median']} "
                f"throughput={e['throughput_median']}/s")
        if "speedup_vs_seq_median" in e:
            line += f" speedup_vs_seq={e['speedup_vs_seq_median']}"
        lines.append(line)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        print(f"BENCH-DEVICE FAIL: {e}", file=sys.stderr)
        sys.exit(1)
