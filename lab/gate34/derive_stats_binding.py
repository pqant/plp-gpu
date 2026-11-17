#!/usr/bin/env python3
"""Binding-regime (Path A) statistical derivation -- PLAN_BINDING_REGIME.md  section 7 (maintainer approved).

derive_stats.py is LOCKED (Gate 3.4, spec 2026-10-03 section 5 / section 7) -- this script does not touch it;
it reads campaign data from a separate clone: results_binding/<REGIME>/B{0,1,2,3}/*.json.

Tests (plan  section 7):
  Primary (within-regime, B0 vs B1 = FSR-on vs FSR-ablation, matched seeds 0..9):
    (i)  volume      B0 vs B1   -> per-instance Wilcoxon + overall, Bonferroni family x2
    (ii) stability   B0 vs B1
  Secondary (regimes across, paired per-instance): stability BR-A vs BR-B,
    each variant (B0/B1/B2/B3), Bonferroni family x4.
  Engagement = 1 - (fallback=True ratio), variant x regime (baseline u=0.2: 360/360
    fallback=True -> %0; plan  section 3.1).

Variant matrix (run_binding.sh with one-to-one, plan  section 4):
  B0 GPU theta=0.9 eps=0.3 T=300s  12 seed | B1 GPU theta=0 eps=0.3 T=120s 10 seed
  B2 CPU theta=0.9 eps=0.3 T=300s  12 seed | B3 CPU single-pass first-fit s0

Note (Gate 3.4 V0-vs-V2 precedent): B0<->B1 pairing is only over common seeds 0..9; the
time budget difference (300 vs 120 s) is a pre-matching protocol decision -- the Gate 3.4
FSR test was like that too.
Safety: time-limited runs are wall-clock dependent; byte-exactness only in the single-pass path.

Determinism (plan  section 3.4): when --repl-dir is given, repeat JSONs are checked
(<repl>/<regime>/<variant>/<inst>_s<seed>_r<k>.json; time_s EXCLUDING all fields
bit-exact). If not given, PENDING is reported (noted in provenance).

Usage (on the server, next to the data):
  python3 derive_stats_binding.py --results-dir <.../results_binding> \
      [--regimes BR-A,BR-B] [--instances BR1,BR2] [--allow-partial] \
      [--repl-dir DIR] [--out-dir DIR] [--campaign "..."]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from scipy import stats

VARIANTS = {
    "B0": {"seeds": 12, "platform": "GPU", "budget_s": 300,
           "config": "theta=0.9, eps=0.3, order=volume (FSR-on)"},
    "B1": {"seeds": 10, "platform": "GPU", "budget_s": 120,
           "config": "theta=0, eps=0.3, order=volume (FSR ablation)"},
    "B2": {"seeds": 12, "platform": "CPU", "budget_s": 300,
           "config": "theta=0.9, eps=0.3, order=volume (X925 pinned)"},
    "B3": {"seeds": 1, "platform": "CPU", "budget_s": None,
           "config": "single pass, order=input, first-fit, eps=0, theta=0.9"},
}
# B0<->B1 within-regime threshold runs only on the shared seeds (12 vs 10)
PAIR_SEEDS = 10
THETA = 0.9  # acceptance threshold (fixed in the campaign)
ALL_INSTANCES = [f"BR{i}" for i in range(1, 16)]
ALL_REGIMES = ["BR-A", "BR-B"]
N_INST = 15
FAMILY_PRIMARY = 2  # Bonferroni family: volume + stability (within-regime)
FAMILY_REGIME = 4   # Bonferroni family: within-regime stability x B0..B3
BASELINE_ENGAGEMENT_NOTE = (
    "Gate 3.4 baseline (mu=0.2, theta=0.9): 180/180 V0 + 180/180 V1 "
    "fallback=True -> engagement %0; best observed stability 0.7068")


def load_runs(results_dir: Path, regimes, only_instances=None):
    """(regime, variant, instance, seed) -> run record (scalar fields + file name)."""
    runs = {}
    for reg in regimes:
        for v in VARIANTS:
            d = results_dir / reg / v
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.json")):
                stem = f.stem
                # <inst>_s<seed> (duplicate files with an r- suffix remain in the directory)
                parts = stem.split("_")
                if len(parts) != 3 or not parts[0].startswith("BR") \
                        or not parts[2].startswith("s") \
                        or not parts[2][1:].isdigit():
                    continue
                inst, seed = parts[0], int(parts[2][1:])
                if only_instances and inst not in only_instances:
                    continue
                try:
                    data = json.loads(f.read_text())
                except (json.JSONDecodeError, ValueError):
                    # run_binding.sh creates the file empty at START -> campaign
                    # during the run (in-flight) empty/partial JSON can appear;
                    # it is skipped; missing_runs in FINAL already catches (525/regime).
                    continue
                if not isinstance(data, dict) or "volume_cm3" not in data:
                    continue
                runs[(reg, v, inst, seed)] = {
                    "volume": data["volume_cm3"],
                    "stability": data["stability_score"],
                    "n_passes": data["n_passes"],
                    "time_s": data["time_s"],
                    "fallback": data["fallback"],
                    "n_boxes": data["n_boxes"],
                    "file": f.name,
                }
    return runs


def missing_runs(runs, regimes, instances):
    missing = []
    for reg in regimes:
        for v, cfg in VARIANTS.items():
            for inst in instances:
                for s in range(cfg["seeds"]):
                    if (reg, v, inst, s) not in runs:
                        missing.append(f"{reg}/{v}/{inst}_s{s}")
    return missing


def wilcoxon_p(a, b):
    """Two-sided Wilcoxon signed-rank p; all differences 0 then p=1.0 (Gate 3.4 mirror)."""
    d = [x - y for x, y in zip(a, b)]
    if all(x == 0 for x in d):
        return 1.0
    try:
        return float(stats.wilcoxon(list(a), list(b)).pvalue)
    except ValueError:  # sifir outside difference missing (degenerate)
        return 1.0


def pair_complete(runs, instances, ka, kb, seeds):
    """Whether the matched (inst, seed) pairs are all full."""
    return all((ka[0], ka[1], i, s) in runs and (kb[0], kb[1], i, s) in runs
               for i in instances for s in range(seeds))


def factor_test(runs, instances, ka, kb, metric, seeds, family):
    """(ka vs kb) per-instance + global Wilcoxon. ka/kb = (regime, variant)."""
    per_inst, ga, gb = {}, [], []
    for inst in instances:
        a = [runs[(ka[0], ka[1], inst, s)][metric] for s in range(seeds)]
        b = [runs[(kb[0], kb[1], inst, s)][metric] for s in range(seeds)]
        p = wilcoxon_p(a, b)
        per_inst[inst] = {
            "p": p, "p_adjusted": p * N_INST, "n_pairs": len(a),
            "mean_a": statistics.mean(a), "mean_b": statistics.mean(b),
        }
        ga += a
        gb += b
    p_overall = wilcoxon_p(ga, gb)
    return {
        "pairing": {"a": f"{ka[0]}/{ka[1]}", "b": f"{kb[0]}/{kb[1]}",
                    "metric": metric, "seeds_paired": seeds},
        "per_instance": per_inst,
        "overall_pvalue": p_overall,
        "overall_pvalue_adjusted": p_overall * N_INST,
        "family_pvalue_adjusted": p_overall * family,
        "family_size": family,
        "n_pairs_total": len(ga),
        "mean_a": statistics.mean(ga),
        "mean_b": statistics.mean(gb),
    }


def engagement_table(runs, regimes, instances):
    """Engagement = 1 - fallback ratio, regime x variant (current running runs)."""
    out = {}
    for reg in regimes:
        out[reg] = {}
        for v, cfg in VARIANTS.items():
            recs = [runs[(reg, v, i, s)] for i in instances
                    for s in range(cfg["seeds"])
                    if (reg, v, i, s) in runs]
            if not recs:
                out[reg][v] = {"n_runs": 0, "status": "NO_DATA_YET"}
                continue
            fb = sum(1 for r in recs if r["fallback"])
            n = len(recs)
            out[reg][v] = {
                "n_runs": n,
                "expected": N_INST * cfg["seeds"],
                "fallback_true": fb,
                "engagement_percent": round(100.0 * (n - fb) / n, 2),
                "stability_mean": round(statistics.mean(r["stability"] for r in recs), 4),
                "stability_max": round(max(r["stability"] for r in recs), 4),
                "n_stability_ge_theta": sum(1 for r in recs
                                            if r["stability"] >= THETA),
                "theta": THETA,
            }
    return out


def variant_stats(runs, regimes, instances):
    """Regime x variant: mean±std (volume, stability) + n_passes/time (drift indicator)."""
    out = {}
    for reg in regimes:
        out[reg] = {}
        for v, cfg in VARIANTS.items():
            per_inst, all_vols, all_sts, all_np = {}, [], [], []
            for inst in instances:
                recs = [runs[(reg, v, inst, s)] for s in range(cfg["seeds"])
                        if (reg, v, inst, s) in runs]
                if not recs:
                    continue
                vols = [r["volume"] for r in recs]
                sts = [r["stability"] for r in recs]
                all_vols += vols
                all_sts += sts
                all_np += [r["n_passes"] for r in recs]
                per_inst[inst] = {
                    "volume_mean": round(statistics.mean(vols), 1),
                    "volume_std": round(statistics.stdev(vols), 1) if len(vols) > 1 else 0.0,
                    "stability_mean": round(statistics.mean(sts), 4),
                    "stability_std": round(statistics.stdev(sts), 4) if len(sts) > 1 else 0.0,
                    "n_passes_mean": round(statistics.mean(r["n_passes"] for r in recs), 1),
                    "fallback_count": sum(1 for r in recs if r["fallback"]),
                }
            if not per_inst:
                out[reg][v] = {"status": "NO_DATA_YET"}
                continue
            out[reg][v] = {
                "volume_mean": round(statistics.mean(all_vols), 1),
                "volume_std": (round(statistics.stdev(all_vols), 1)
                               if len(all_vols) > 1 else 0.0),
                "stability_mean": round(statistics.mean(all_sts), 4),
                "n_passes_mean": round(statistics.mean(all_np), 1),
                "time_s_sum": round(statistics.fsum(
                    runs[(reg, v, i, s)]["time_s"] for i in instances
                    for s in range(cfg["seeds"]) if (reg, v, i, s) in runs), 1),
                "per_instance": per_inst,
            }
    return out


def check_determinism(repl_dir: Path, runs, regimes, instances):
    """<inst>_s<seed>_r<k>.json groups: time_s EXCLUDING all fields must be bit-exact."""
    if not repl_dir or not repl_dir.is_dir():
        return {"status": "PENDING",
                "note": ("--repl-dir not given; acceptance acceptance single-pass x3 "
                         "bit-exact measurement (cp-135) in provenance; final report for "
                         "again kos or --repl-dir ver")}
    groups = {}
    for reg in regimes:
        for v in VARIANTS:
            d = repl_dir / reg / v
            if not d.is_dir():
                continue
            for f in d.glob("*.json"):
                stem = f.stem
                if "_r" not in stem:
                    continue
                base, rep = stem.rsplit("_r", 1)
                if not rep.isdigit():
                    continue
                groups.setdefault((reg, v, base), []).append(f)
    out, n_ok, n_fail = {}, 0, 0
    for (reg, v, base), files in sorted(groups.items()):
        if len(files) < 2:
            continue
        fields = None
        ok = True
        for f in files:
            data = json.loads(f.read_text())
            data.pop("time_s", None)
            if fields is None:
                fields = json.dumps(data, sort_keys=True)
            elif json.dumps(data, sort_keys=True) != fields:
                ok = False
        key = f"{reg}/{v}/{base}"
        out[key] = {"reps": len(files), "bit_exact_excl_time_s": ok}
        n_ok += ok
        n_fail += (not ok)
    status = "FAIL" if n_fail else ("OK" if n_ok else "EMPTY")
    return {"status": status,
            "n_groups_ok": n_ok, "n_groups_fail": n_fail, "groups": out}


def derive(runs, regimes, instances, allow_partial, repl_check):
    tests, pending = {}, []

    # --- primary family: within-regime B0 vs B1 (only BR-A and BR-B full required) ---
    primary = {}
    for reg in regimes:
        primary[reg] = {}
        for name, metric in (("volume_b0_vs_b1", "volume"),
                             ("stability_b0_vs_b1", "stability")):
            ka, kb = (reg, "B0"), (reg, "B1")
            if pair_complete(runs, instances, ka, kb, PAIR_SEEDS):
                primary[reg][name] = factor_test(
                    runs, instances, ka, kb, metric, PAIR_SEEDS, FAMILY_PRIMARY)
            else:
                pending.append(f"{reg}/{name}: missing cift (B0/B1 seed 0..{PAIR_SEEDS - 1})")
    tests["ablation_within_regime"] = primary

    # --- Secondary family: regimes across paired stability (each variant) ---
    regime_cmp = {}
    if len(regimes) == 2 and all(r in ALL_REGIMES for r in regimes):
        for v, cfg in VARIANTS.items():
            ka, kb = (regimes[0], v), (regimes[1], v)
            if pair_complete(runs, instances, ka, kb, cfg["seeds"]):
                regime_cmp[v] = factor_test(
                    runs, instances, ka, kb, "stability", cfg["seeds"], FAMILY_REGIME)
            else:
                pending.append(f"regime_cmp/{v}: missing cift "
                               f"({regimes[0]} vs {regimes[1]})")
    else:
        pending.append("regime_cmp: two regime (BR-A + BR-B) together not given")
    tests["regime_comparison_stability"] = regime_cmp

    sig_primary = {
        reg: {
            name: (t["family_pvalue_adjusted"] < 0.05)
            if t else None
            for name, t in ((n, primary[reg].get(n)) for n in
                            ("volume_b0_vs_b1", "stability_b0_vs_b1"))
        } for reg in regimes
    }
    tests["significance"] = {
        "method": "Wilcoxon signed-rank (two-sided, scipy default, zero_method=wilcox, "
                  "continuity correction MISSING) -- Gate 3.4 protocol",
        "threshold": 0.05,
        "bonferroni": {
            "per_instance_factor": N_INST,
            "primary_family_factor": FAMILY_PRIMARY,
            "regime_family_factor": FAMILY_REGIME,
        },
        "significant_primary_family_adjusted": sig_primary,
    }

    summary = {
        "engagement": engagement_table(runs, regimes, instances),
        "baseline_engagement_note": BASELINE_ENGAGEMENT_NOTE,
        "variant_stats": variant_stats(runs, regimes, instances),
        "determinism": repl_check,
        "pending": pending if (allow_partial and pending) else (pending or None),
    }
    return summary, tests


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", required=True,
                    help="directory containing the BR-A/BR-B sub-directories (results_binding)")
    ap.add_argument("--out-dir", help="Output directory (default: results-dir/derived)")
    ap.add_argument("--regimes", default="BR-A,BR-B", help="e.g. BR-A (interim read)")
    ap.add_argument("--instances", help="subset, e.g. BR1,BR2 (for testing)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="if runs are missing, leave tests PENDING and continue "
                         "(mid-campaign interim read; do not use for FINAL)")
    ap.add_argument("--repl-dir", help="determinism duplicate JSONs (optional)")
    ap.add_argument("--campaign", default="binding-regime (Path A, 2026-10-31 start)")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    instances = ([i.strip() for i in args.instances.split(",")]
                 if args.instances else ALL_INSTANCES)

    runs = load_runs(results_dir, regimes, instances)
    missing = missing_runs(runs, regimes, instances)
    if missing and not args.allow_partial:
        print(f"MISSING RUNS ({len(missing)}):", file=sys.stderr)
        for m in missing[:30]:
            print(f"  {m}", file=sys.stderr)
        if len(missing) > 30:
            print(f"  ... +{len(missing) - 30} more", file=sys.stderr)
        raise SystemExit(
            "No runs for selected regime+instances -- final derivation NOT RUN "
            "(525/regime full expected at campaign end; use --allow-partial for interim read).")

    repl_check = check_determinism(
        Path(args.repl_dir) if args.repl_dir else None, runs, regimes, instances)
    summary, tests = derive(runs, regimes, instances, args.allow_partial, repl_check)
    summary["provenance"] = {
        "campaign": args.campaign,
        "plan": "PLAN_BINDING_REGIME.md (maintainer approval 2026-10-31)",
        "protocol": "run_binding.sh (run_gate34.sh skeleton); derive_stats.py LOCKED "
                    "-- this clone reads only results_binding/",
        "mu_map": {"BR-A": 0.25, "BR-B": 0.28},
        "a_lat_g": 0.3, "theta": THETA,
        "shared_service_condition": "OPEN (fixed condition, co-resident -- wall-clock is affected, "
                          "placement deterministic)",
        "pairs_note": ("B0<->B1 share only the common seeds 0..9; the time-budget difference is a protocol "
                       "decision (Gate 3.4 V0-vs-V2 precedent)"),
    }

    for name, obj in (("binding_summary.json", summary),
                      ("binding_tests.json", tests)):
        p = out_dir / name
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        print(f"WROTE {p}")

    # --- stdout summary ---
    print("=== Binding-regime statistical summary ===")
    for reg in regimes:
        print(f"--- {reg} ---")
        for v in VARIANTS:
            e = summary["engagement"][reg][v]
            if e.get("n_runs", 0) == 0:
                print(f"{v}: NO_DATA_YET")
                continue
            print(f"{v}: n={e['n_runs']}/{e['expected']}  "
                  f"engagement={e['engagement_percent']}%  "
                  f"stability_mean={e['stability_mean']}  "
                  f"stability_max={e['stability_max']}  "
                  f"score>=theta: {e['n_stability_ge_theta']}")
        for name in ("volume_b0_vs_b1", "stability_b0_vs_b1"):
            t = tests["ablation_within_regime"][reg].get(name)
            if t:
                print(f"{reg} {name}: p_overall={t['overall_pvalue']:.3g} "
                      f"(fam-adj {t['family_pvalue_adjusted']:.3g})  "
                      f"mean_a={t['mean_a']:.4g} vs mean_b={t['mean_b']:.4g}")
    if tests["regime_comparison_stability"]:
        for v, t in tests["regime_comparison_stability"].items():
            print(f"regime {v}: p_overall={t['overall_pvalue']:.3g} "
                  f"(fam-adj {t['family_pvalue_adjusted']:.3g})  "
                  f"mean {regimes[0]}={t['mean_a']:.4f} vs {regimes[1]}={t['mean_b']:.4f}")
    if summary.get("pending"):
        print("PENDING:", "; ".join(summary["pending"]))


if __name__ == "__main__":
    main()
