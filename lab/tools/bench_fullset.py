#!/usr/bin/env python3
"""PHASE 5 (Turn 12) -- controlled benchmark, full 15-instance set (spec  section 10 Phase 5+6+7).

New file within the frozen boundary (measurement script; frozen bench_device.py /
bench_pass_batch.py UNCHANGED). Same method as bench_device.py: two-point
init-cancelling (t=5 vs t=15, same seed -> steady-state marginal cost),
≥5 reps, median, S,L / L,S order return, per-rep nvidia-smi snapshot.

Model matrix / instance (spec  section 8):
  CPU  : gpu/plp_gpu      --seed 0 --eps 0.3 --theta 0.9      (1 core, oracle) -> T_CPU
  K=1  : gpu/plp_gpu_cuda --device 1    (FAIR AXIS: K=1 GPU vs 1-core CPU)
  K=16 : gpu/plp_gpu_cuda --device 16   (E/H -- MAIN CLAIM, per-row ms)
  A    : gpu/plp_gpu_cuda fresh process --time 5 x3 (wall, process overhead included)
Intra-rep interleave (same contention window -> same-window S ratio):
  rep i = CPU pair + K=1 pair + K=16 pair   (Turn 11: contention ≠ util %;
  same-window ratio = robust signal).
S / rep:  S_E    = T_CPU / per_row(K=16)   (main claim)
          S_fair = T_CPU / per_pass(K=1)   (fair axis)
          S_A    = median(T_CPU) / per_row(A)   (cold fresh-process regime)

usage: bench_fullset.py [reps] [--instances BR3_050,BR4_050] [--out DIR]
                        [--resume DIR] [--cpu-bin P] [--gpu-bin P]
  defaults: 5 rep, all 15 (BR1_050..BR15_050 natural sort), results/
Writes <out>/<inst>.json (instance checkpoint; --resume = continue from checkpoints in the directory)
+ summary.json + summary.md.
rc: 0 = all instances ≥5 valid reps / 2 = partial (some instance <5 valid)
    / 1 = error (binary rc, broken JSON, resume directory missing).
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent  # Spark: plp-parity/
CFG = ["--seed", "0", "--eps", "0.3", "--theta", "0.9"]
K16 = 16
MIN_DELTA = 200  # bench_device.py with same


def run_bin(bin_path, instance, t, device=None):
    cmd = [str(bin_path), instance, *CFG, "--time", str(t), "--json"]
    if device is not None:
        cmd += ["--device", str(device)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{Path(bin_path).name} rc={p.returncode}: {p.stderr[-300:]}")
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"{Path(bin_path).name} broken JSON: {e}") from e


def gpu_util():
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        return "n/a"
    return p.stdout.strip().replace(" ", "") if p.returncode == 0 else "n/a"


def shared_service_state():
    try:
        p = subprocess.run(["nvidia-smi",
                            "--query-compute-apps=process_name,used_memory",
                            "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        return "n/a"
    return "; ".join(l.strip() for l in p.stdout.splitlines() if l.strip()) or "none"


def util_int(u):
    try:
        return int(u.rstrip("%"))
    except (ValueError, AttributeError):
        return None


def two_point(bin_path, instance, t_pair, device=None):
    """Two-point: (per_pass_ms, n_short, n_long) -- delta < MIN_DELTA then None."""
    r = {}
    for t in t_pair:
        r[t] = run_bin(bin_path, instance, t, device)
    a, b = r[t_pair[0]], r[t_pair[1]]
    s, l = (a, b) if b["n_passes"] >= a["n_passes"] else (b, a)
    d = l["n_passes"] - s["n_passes"]
    if d < MIN_DELTA:
        return None
    return (l["time_s"] - s["time_s"]) * 1000.0 / d, s["n_passes"], l["n_passes"]


def bench_rep(i, cpu_bin, gpu_bin, instance):
    """Single rep: CPU + K=1 + K=16 pairs SAME in the window, sequentially."""
    fwd = (i % 2 == 1)
    pair = (5, 15) if fwd else (15, 5)
    rep = {"rep": i, "order": "S,L" if fwd else "L,S"}
    ok = True
    for name, args in (("cpu", (cpu_bin, None)), ("k1", (gpu_bin, 1)),
                       ("k16", (gpu_bin, K16))):
        try:
            res = two_point(args[0], instance, pair, args[1])
        except RuntimeError as e:
            rep[name] = {"valid": False, "error": str(e)}
            ok = False
            continue
        util = gpu_util()
        if res is None:
            rep[name] = {"valid": False, "util": util}
            ok = False
            continue
        ms, ns, nl = res
        e = {"per_pass_ms": round(ms, 4), "n_short": ns, "n_long": nl,
             "util": util, "valid": True}
        if name == "k16":
            e["per_row_ms"] = round(ms / K16, 4)
        rep[name] = e
    if ok:
        rep["S_E"] = round(rep["cpu"]["per_pass_ms"] / rep["k16"]["per_row_ms"], 3)
        rep["S_fair"] = round(rep["cpu"]["per_pass_ms"] / rep["k1"]["per_pass_ms"], 3)
    rep["valid"] = ok
    return rep


def model_a(gpu_bin, instance, n=3):
    """A (GPU cold, fresh process): wall, process overhead included (K=16, --time 5)."""
    runs = []
    for _ in range(n):
        t0 = time.monotonic()
        try:
            r = run_bin(gpu_bin, instance, 5, K16)
            wall_ms = (time.monotonic() - t0) * 1000.0
            runs.append({"wall_ms": round(wall_ms, 1), "n_passes": r["n_passes"],
                         "per_pass_incl_ms": round(wall_ms / r["n_passes"], 4),
                         "per_row_incl_ms": round(wall_ms / K16 / r["n_passes"], 4),
                         "util": gpu_util()})
        except RuntimeError as e:
            runs.append({"valid": False, "error": str(e)})
    return runs


def med(xs):
    return round(statistics.median(xs), 4) if xs else None


def std(xs):
    return round(statistics.stdev(xs), 4) if len(xs) >= 2 else 0.0


def bench_instance(inst, cpu_bin, gpu_bin, reps):
    instance = str(WS / "data" / f"{inst}.txt")
    rec = {"instance": inst,
           "config": "seed 0, eps 0.3, theta 0.9, K=16, two-point t=5/15",
           "shared_service_state": shared_service_state(),
           "start": time.strftime("%Y-%m-%d %H:%M:%S"),
           "reps": []}
    print(f"[START] {inst}  shared_service={rec['shared_service_state']}  util={gpu_util()}", flush=True)
    for i in range(1, reps + 1):
        try:
            rep = bench_rep(i, cpu_bin, gpu_bin, instance)
        except RuntimeError as e:  # two_point outside beklenmedik
            rep = {"rep": i, "valid": False, "error": str(e)}
        rec["reps"].append(rep)
        if rep.get("valid"):
            line = (f"{inst} rep{rep['rep']} [{rep['order']}]: "
                    f"cpu={rep['cpu']['per_pass_ms']} k1={rep['k1']['per_pass_ms']} "
                    f"k16row={rep['k16']['per_row_ms']} "
                    f"S_E={rep['S_E']} S_fair={rep['S_fair']} "
                    f"util={rep['cpu']['util']}/{rep['k1']['util']}/{rep['k16']['util']}")
        else:
            errs = {k: v.get("error", "delta<200") for k, v in rep.items()
                    if isinstance(v, dict) and not v.get("valid")}
            line = f"{inst} rep{rep['rep']} INVALID: {errs}"
        print(line, flush=True)
    valid = [r for r in rec["reps"] if r.get("valid")]
    if len(valid) < 5:
        need = 5 - len(valid)
        print(f"[RETRY] {inst} valid rep {len(valid)}/5 -> +{need} rep", flush=True)
        for i in range(reps + 1, reps + 1 + need):
            rep = bench_rep(i, cpu_bin, gpu_bin, instance)
            rec["reps"].append(rep)
            print(f"{inst} retry-rep{rep['rep']}: "
                  f"{'OK S_E=' + str(rep.get('S_E')) if rep.get('valid') else 'INVALID'}",
                  flush=True)
        valid = [r for r in rec["reps"] if r.get("valid")]
    rec["A"] = model_a(gpu_bin, instance)
    m_cpu = [r["cpu"]["per_pass_ms"] for r in valid]
    m_k1 = [r["k1"]["per_pass_ms"] for r in valid]
    m_k16 = [r["k16"]["per_row_ms"] for r in valid]
    m_se = [r["S_E"] for r in valid]
    m_sf = [r["S_fair"] for r in valid]
    a_ok = [a for a in rec["A"] if "per_row_incl_ms" in a]
    m = {"n_valid_reps": len(valid),
         "cpu_per_pass_ms": med(m_cpu), "cpu_std": std(m_cpu),
         "k1_per_pass_ms": med(m_k1), "k1_std": std(m_k1),
         "k16_per_row_ms": med(m_k16), "k16_std": std(m_k16),
         "S_E_median": med(m_se), "S_fair_median": med(m_sf)}
    if a_ok and m_cpu:
        m["A_per_row_incl_ms"] = med([a["per_row_incl_ms"] for a in a_ok])
        m["A_wall_ms_median"] = med([a["wall_ms"] for a in a_ok])
        m["S_A_median"] = round(med(m_cpu) / med([a["per_row_incl_ms"] for a in a_ok]), 3)
    rec["medians"] = m
    rec["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    us = [util_int(r["k16"]["util"]) for r in valid]
    us = [u for u in us if u is not None]
    rec["row"] = {"instance": inst,
                  "cpu_ms": m["cpu_per_pass_ms"], "k1_ms": m["k1_per_pass_ms"],
                  "k16_row_ms": m["k16_per_row_ms"],
                  "S_E": m["S_E_median"], "S_fair": m["S_fair_median"],
                  "S_A": m.get("S_A_median"), "n_reps": len(valid),
                  "util_range_k16": f"{min(us)}-{max(us)}%" if us else "n/a"}
    print(f"[DONE] {inst}: cpu={m['cpu_per_pass_ms']} k1={m['k1_per_pass_ms']} "
          f"k16row={m['k16_per_row_ms']} S_E={m['S_E_median']} "
          f"S_fair={m['S_fair_median']} S_A={m.get('S_A_median')} n={len(valid)}",
          flush=True)
    return rec


def main() -> int:
    raw = sys.argv[1:]
    vals = {}
    for flag in ("--instances", "--out", "--resume", "--cpu-bin", "--gpu-bin"):
        if flag in raw:
            i = raw.index(flag)
            vals[flag] = raw[i + 1]
            del raw[i:i + 2]
    args = [a for a in raw if not a.startswith("--")]

    reps = int(args[0]) if args else 5
    if "--resume" in vals:
        out = Path(vals["--resume"])
        if not out.is_dir():
            print(f"RESUME DIRECTORY MISSING: {out}", file=sys.stderr)
            return 1
    else:
        out = Path(vals.get("--out", str(WS / "results"))) / \
            f"benchfullset_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    cpu_bin = Path(vals.get("--cpu-bin", str(WS / "gpu" / "plp_gpu")))
    gpu_bin = Path(vals.get("--gpu-bin", str(WS / "gpu" / "plp_gpu_cuda")))
    if "--instances" in vals:
        names = [x for x in vals["--instances"].split(",") if x]
    else:
        names = [f"BR{n}_050" for n in range(1, 16)]
    names.sort(key=lambda x: int(x.split("_")[0][2:]))  # natural: BR2 < BR10

    print(f"PHASE5 CAMPAIGN: {len(names)} instance x {reps} rep + Ax3  out={out}",
          flush=True)
    rows, complete = [], 0
    for inst in names:
        inst_file = out / f"{inst}.json"
        if inst_file.exists():
            try:
                d = json.loads(inst_file.read_text())
                if d["medians"]["n_valid_reps"] >= 5:
                    rows.append(d["row"])
                    complete += 1
                    print(f"[SKIP] {inst} (checkpoint: S_E={d['row']['S_E']})",
                          flush=True)
                    continue
            except (json.JSONDecodeError, KeyError):
                print(f"[REDO] {inst} checkpoint broken -> repeat", flush=True)
        rec = bench_instance(inst, cpu_bin, gpu_bin, reps)
        inst_file.write_text(json.dumps(rec, indent=1))
        rows.append(rec["row"])
        complete += 1 if rec["medians"]["n_valid_reps"] >= 5 else 0

    def col(key):
        return [r[key] for r in rows if r.get(key) is not None]

    full = {"n_instances": len(rows), "n_complete": complete,
            "out_dir": str(out),
            "S_E": {"median": med(col("S_E")), "min": min(col("S_E")),
                    "max": max(col("S_E"))},
            "S_fair": {"median": med(col("S_fair")), "min": min(col("S_fair")),
                       "max": max(col("S_fair"))},
            "S_A": {"median": med(col("S_A"))} if col("S_A") else {},
            "rows": rows}
    (out / "summary.json").write_text(json.dumps(full, indent=1))

    md = ["# PHASE 5 -- full-set controlled benchmark (Turn 12)",
          f"- config: {CFG[1:]} K=16 / two-point t=5/15 / {reps} rep (A: 3)",
          f"- run directory: `{out}`",
          "- S_E = T_CPU/per_row(K=16) [main claim E/H] / S_fair = T_CPU/per_pass(K=1) "
          "[fair axis] / S_A = T_CPU/per_row(A-cold) [fresh process]", "",
          "| instance | CPU ms/pass | K=1 ms/pass | K=16 ms/row | S_E | S_fair | S_A | reps | util(K16) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['instance']} | {r['cpu_ms']} | {r['k1_ms']} | "
                  f"{r['k16_row_ms']} | {r['S_E']} | {r['S_fair']} | {r['S_A']} | "
                  f"{r['n_reps']} | {r['util_range_k16']} |")
    md += ["",
           f"**15-instance MEDIAN: S_E = {full['S_E']['median']} "
           f"({full['S_E']['min']}-{full['S_E']['max']}) / "
           f"S_fair = {full['S_fair']['median']} "
           f"({full['S_fair']['min']}-{full['S_fair']['max']}) / "
           f"S_A = {full['S_A'].get('median')}**"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    print(f"PHASE5 RESULT: {complete}/{len(rows)} instance ≥5 valid rep", flush=True)
    return 0 if complete == len(rows) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        print(f"BENCH-FULLSET FAIL: {e}", file=sys.stderr)
        sys.exit(1)
