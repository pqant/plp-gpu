#!/usr/bin/env python3
"""Gate 3.4 statistical derivation -- spec 2026-10-03-stage3-experiment-spec.md  section 5 +  section 7 (LOCKED).

Produces two outputs from campaign run JSONs (V0..V3):
  results/ablation_summary.json
  results/statistical_tests.json
-> engine: paper-pipeline `--resolve-claim` x6 + `--render` (Gate 3.5).

Pairs (spec  section 5):
  GPU factor        V0 vs V1, (instance, seed i), i=0..11   -> packed volume
  FSR factor        V2 vs V0, (instance, seed i), i=0..9    -> stability score
  Heuristic factor  V3 (s0, single pass) vs V0, i=0..9         -> packed volume

Correction (spec  section 5): per-instance p_i x N_inst / global p x N_inst / family x3
(Bonferroni, threshold 0.0167). Wilcoxon signed-rank, two-sided, scipy defaults
(zero_method="wilcox", continuity correction MISSING).

Completeness: ALL runs of the selected instance subset, otherwise the script halts
(missing/partial instances break the statistics). at campaign end 15/15 full is expected.

NOT -- speedup: `computational_speedup_ratio` does NOT use the 2026-10-04 regime
speedup (wall time including spawn, DEPRECATED); the Phase 5 controlled benchmark
value (Turn 12, 2026-10-08, locked 8bc7debe) is used -> --speedup + --speedup-source.

Usage:
  .venv/bin/python derive_stats.py --results-dir <V0..V3 containing directory> \
      --speedup 21.7 --speedup-source "Turn 12 PHASE 5: S_E calm (eb38dd5)" \
      [--out-dir DIR] [--instances BR1,BR2] [--campaign "..."]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from scipy import stats

VARIANTS = {
    "V0": {"seeds": 12, "platform": "GPU", "budget_s": 300},
    "V1": {"seeds": 12, "platform": "CPU", "budget_s": 300},
    "V2": {"seeds": 10, "platform": "GPU", "budget_s": 120},
    "V3": {"seeds": 1, "platform": "GPU", "budget_s": 120},
}
ALL_INSTANCES = [f"BR{i}" for i in range(1, 16)]
N_INST = 15
FAMILY = 3  # Bonferroni family: FSR + GPU + heuristic


def load_runs(results_dir: Path, only_instances=None):
    """(variant, instance, seed) -> run records (scalar fields)."""
    runs = {}
    for v in VARIANTS:
        d = results_dir / v
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            parts = f.stem.split("_")
            if len(parts) != 3 or not parts[0].startswith("BR") \
                    or not parts[2].startswith("s"):
                continue
            inst, seed = parts[0], int(parts[2][1:])
            if only_instances and inst not in only_instances:
                continue
            data = json.loads(f.read_text())
            runs[(v, inst, seed)] = {
                "volume": data["volume_cm3"],
                "stability": data["stability_score"],
                "n_passes": data["n_passes"],
                "time_s": data["time_s"],
                "fallback": data["fallback"],
                "n_boxes": data["n_boxes"],
                "file": f.name,
            }
    return runs


def missing_runs(runs, instances):
    missing = []
    for v, cfg in VARIANTS.items():
        for inst in instances:
            for s in range(cfg["seeds"]):
                if (v, inst, s) not in runs:
                    missing.append(f"{v}/{inst}_s{s}")
    return missing


def wilcoxon_p(a, b):
    """Two-sided Wilcoxon signed-rank p; all differences 0 then p=1.0."""
    d = [x - y for x, y in zip(a, b)]
    if all(x == 0 for x in d):
        return 1.0
    try:
        return float(stats.wilcoxon(list(a), list(b)).pvalue)
    except ValueError:  # sifir outside difference missing (degenerate)
        return 1.0


def factor_test(runs, instances, va, etc, metric, seeds, vb_single=False):
    """(va vs etc) for per-instance + global Wilcoxon. vb_single: etc is the single RUNS
    (V3) -> each seed with same etc value is matched."""
    per_inst, ga, gb = {}, [], []
    for inst in instances:
        a = [runs[(va, inst, s)][metric] for s in range(seeds)]
        if vb_single:
            b = [runs[(etc, inst, 0)][metric]] * seeds
        else:
            b = [runs[(etc, inst, s)][metric] for s in range(seeds)]
        p = wilcoxon_p(a, b)
        per_inst[inst] = {
            "p": p, "p_adjusted": p * N_INST, "n_pairs": len(a),
            "mean_a": statistics.mean(a), "mean_b": statistics.mean(b),
        }
        ga += a
        gb += b
    p_overall = wilcoxon_p(ga, gb)
    return {
        "per_instance": per_inst,
        "overall_pvalue": p_overall,
        "overall_pvalue_adjusted": p_overall * N_INST,
        "n_pairs_total": len(ga),
        "mean_a": statistics.mean(ga),
        "mean_b": statistics.mean(gb),
    }


def variant_summary(runs, instances):
    """Variant x instance: mean±std (volume, stability) + n_passes/time/fallback."""
    out = {}
    for v, cfg in VARIANTS.items():
        per_inst, all_vols, all_sts = {}, [], []
        for inst in instances:
            recs = [runs[(v, inst, s)] for s in range(cfg["seeds"])]
            vols = [r["volume"] for r in recs]
            sts = [r["stability"] for r in recs]
            all_vols += vols
            all_sts += sts
            per_inst[inst] = {
                "volume_mean": statistics.mean(vols),
                "volume_std": statistics.stdev(vols) if len(vols) > 1 else 0.0,
                "stability_mean": statistics.mean(sts),
                "stability_std": statistics.stdev(sts) if len(sts) > 1 else 0.0,
                "n_passes_mean": statistics.mean(r["n_passes"] for r in recs),
                "time_s_sum": statistics.fsum(r["time_s"] for r in recs),
                "fallback_count": sum(1 for r in recs if r["fallback"]),
            }
        out[v] = {
            "per_instance": per_inst,
            "volume_mean": statistics.mean(all_vols),
            "volume_std": statistics.stdev(all_vols),
            "stability_mean": statistics.mean(all_sts),
        }
    return out


def derive(runs, instances, speedup, speedup_source, provenance):
    n_inst = len(instances)
    vsum = variant_summary(runs, instances)

    # --- faktor tests (spec  section 5) ---
    gpu = factor_test(runs, instances, "V0", "V1", "volume", 12)
    fsr = factor_test(runs, instances, "V2", "V0", "stability", 10)
    heur = factor_test(runs, instances, "V0", "V3", "volume", 10, vb_single=True)

    # --- volume improvement: MAIN = V0 vs V3 (first-fit constructive baseline) ---
    # D1 decision (maintainer, 2026-10-10; 10-04 with the decision compatible: "%12 volume sentence = V0 vs V3")
    ff_mean = vsum["V3"]["volume_mean"]  # V3: 1 RUNS/instance (s0, single pass)
    improvement_pct = (vsum["V0"]["volume_mean"] - ff_mean) / ff_mean * 100
    # Secondary: V0 vs V1 (GPU vs CPU) -- protocol + remains in statistical_tests
    gpu_total = sum(runs[("V0", i, s)]["volume"]
                    for i in instances for s in range(12))
    cpu_total = sum(runs[("V1", i, s)]["volume"]
                    for i in instances for s in range(12))
    improvement_pct_v0v1 = (gpu_total - cpu_total) / cpu_total * 100
    per_inst_impr_v0v3 = {
        i: ((vsum["V0"]["per_instance"][i]["volume_mean"]
             - runs[("V3", i, 0)]["volume"])
            / runs[("V3", i, 0)]["volume"] * 100)
        for i in instances
    }
    per_inst_impr = {
        i: ((sum(runs[("V0", i, s)]["volume"] for s in range(12))
             - sum(runs[("V1", i, s)]["volume"] for s in range(12)))
            / sum(runs[("V1", i, s)]["volume"] for s in range(12)) * 100)
        for i in instances
    }

    # --- window drift indicator: n_passes (shared_service load pass count depresses) ---
    drift = {}
    for v in VARIANTS:
        all_np = [runs[(v, i, s)]["n_passes"] for i in instances
                  for s in range(VARIANTS[v]["seeds"])]
        drift[v] = {
            "n_passes_mean": round(statistics.mean(all_np), 1),
            "n_passes_by_instance": {
                i: round(vsum[v]["per_instance"][i]["n_passes_mean"], 1)
                for i in instances},
        }
    v1_rep_sigma = {
        i: round(vsum["V1"]["per_instance"][i]["volume_std"], 1)
        for i in instances}

    # --- ablation_summary.json (spec  section 7) ---
    ablation = {
        "ablation_speedup_volume": {
            "value": {
                "packed_volume_improvement_percent": round(improvement_pct, 2),
                "computational_speedup_ratio": speedup,
                "baseline": ("first-fit constructive baseline (V3: deterministic, "
                             "input order, single pass)"),
                "gpu_hardware": "NVIDIA DGX Spark (GB10, 128GB unified)",
                # Secondary comparison kept OPEN ('GPU > CPU' not written):
                "volume_change_vs_cpu_percent": round(improvement_pct_v0v1, 2),
                "volume_change_vs_cpu_note": ("V0 vs V1, 180 matched pairs; NEGATIVE "
                                              "-- GPU does NOT beat CPU on volume "
                                              "(parity within 0.7%); see "
                                              "per_instance_pvalues"),
            },
            "source": "Section 5: Computational experiments and ablation studies",
            "protocol": {
                "speedup_regime": (
                    "2026-10-04 speedup regime DEPRECATED (spawn-inclusive wall; "
                    "superseded by Phase 5). Value from Phase 5 controlled "
                    f"benchmark: {speedup_source}"),
                "quality_regime": {
                    "time_limit_s": {v: c["budget_s"] for v, c in VARIANTS.items()},
                    "seeds": {v: c["seeds"] for v, c in VARIANTS.items()},
                    "selection": ("eps-greedy eps=0.3 (V0/V1/V2); "
                                  "deterministic first-fit, 1 pass (V3)"),
                },
                "instances": instances,
                "cpu_volume_total": cpu_total,
                "gpu_volume_total": gpu_total,
                "cpu_time_total_s": round(sum(
                    runs[("V1", i, s)]["time_s"] for i in instances
                    for s in range(12)), 1),
                "gpu_time_total_s": round(sum(
                    runs[("V0", i, s)]["time_s"] for i in instances
                    for s in range(12)), 1),
                "stability_score_cpu": round(vsum["V1"]["stability_mean"], 4),
                "stability_score_gpu": round(vsum["V0"]["stability_mean"], 4),
                "ablation_v2_nofsr": {
                    "volume_mean": round(vsum["V2"]["volume_mean"], 1),
                    "stability_mean": round(vsum["V2"]["stability_mean"], 4),
                    "seeds": 10,
                },
                "ablation_v3_nohuristics": {
                    "volume_mean": round(vsum["V3"]["volume_mean"], 1),
                    "stability_mean": round(vsum["V3"]["stability_mean"], 4),
                    "seeds": 1,
                },
                "v0_vs_v3_volume_change_by_instance_percent": {
                    i: round(per_inst_impr_v0v3[i], 2) for i in instances},
                "v0_vs_v1_volume_change_by_instance_percent": {
                    i: round(per_inst_impr[i], 2) for i in instances},
                "v0_vs_v1_mean_volume_change_by_instance_percent": round(
                    statistics.mean(per_inst_impr.values()), 2),
                # spec  section 5: "Each variant for mean ± std (contract  section 4) is reported"
                "variant_stats": {
                    v: {
                        "volume_mean": round(vsum[v]["volume_mean"], 1),
                        "volume_std": round(vsum[v]["volume_std"], 1),
                        "stability_mean": round(vsum[v]["stability_mean"], 4),
                        "per_instance": {
                            i: {
                                "volume_mean": round(p["volume_mean"], 1),
                                "volume_std": round(p["volume_std"], 1),
                                "stability_mean": round(p["stability_mean"], 4),
                                "stability_std": round(p["stability_std"], 4),
                                "n_passes_mean": round(p["n_passes_mean"], 1),
                                "fallback_count": p["fallback_count"],
                            }
                            for i, p in vsum[v]["per_instance"].items()
                        },
                    }
                    for v in VARIANTS
                },
                "window_drift": {
                    "shared_service_condition": "OPEN (fixed condition, 2026-10-04/05 decisions)",
                    "n_passes": drift,
                    "v1_rep_volume_std_by_instance": v1_rep_sigma,
                    "note": ("n_passes shared_service to the window depends on (heavy = few passes); "
                             "within-instance V0->V2 interleave (~80 min block) drift "
                             "bounds; per-pass normalization with this data is possible"),
                },
                "provenance": provenance,
            },
        },
        # engine --resolve-claim: result JSON empty olmayan 'metrics' dict ister
        "metrics": {
            "packed_volume_improvement_percent": f"{improvement_pct:.1f}",
            "computational_speedup_ratio": f"{speedup:g}",
            "improvement_baseline": "first-fit constructive baseline (V3)",
            "volume_change_vs_cpu_percent": f"{improvement_pct_v0v1:.1f}",
            "stability_score_gpu": f"{vsum['V0']['stability_mean']:.3f}",
            "stability_score_cpu": f"{vsum['V1']['stability_mean']:.3f}",
        },
    }

    # --- statistical_tests.json (spec  section 7) ---
    adj_thr = 0.05 / FAMILY
    per_sig_adj = [i for i, t in gpu["per_instance"].items()
                   if t["p_adjusted"] < 0.05]
    per_sig_raw = [i for i, t in gpu["per_instance"].items()
                   if t["p"] < 0.05]
    tests = {
        "ablation_pvalues": {
            "value": {
                "FSR_constraint_pvalue": fsr["overall_pvalue"],
                "GPU_acceleration_pvalue": gpu["overall_pvalue"],
                "search_heuristic_pvalue": heur["overall_pvalue"],
                "correction_method": "Bonferroni",
                "significance_threshold": 0.05,
                "bonferroni_factor": FAMILY,
                "bonferroni_adjusted_threshold": round(adj_thr, 4),
                "metrics": {"FSR": "stability_score", "GPU": "packed_volume",
                            "heuristic": "packed_volume"},
                # family correction (x3) after: p_adj = px3, threshold 0.05
                "family_adjusted": {
                    "FSR_constraint_pvalue_adjusted":
                        round(fsr["overall_pvalue"] * FAMILY, 6),
                    "GPU_acceleration_pvalue_adjusted":
                        round(gpu["overall_pvalue"] * FAMILY, 6),
                    "search_heuristic_pvalue_adjusted":
                        round(heur["overall_pvalue"] * FAMILY, 6),
                    "significant_at_005_after_family_bonferroni": {
                        "FSR": fsr["overall_pvalue"] * FAMILY < 0.05,
                        "GPU": gpu["overall_pvalue"] * FAMILY < 0.05,
                        "heuristic": heur["overall_pvalue"] * FAMILY < 0.05,
                    },
                },
            },
        },
        "per_instance_pvalues": {
            "value": {
                "test_type": "Wilcoxon signed-rank",
                "overall_pvalue": gpu["overall_pvalue"],
                "bonferroni_adjusted_pvalue": gpu["overall_pvalue_adjusted"],
                "num_instances_tested": n_inst,
                # Net fields -- field name semantics one-to-one (rewrite safety).
                # Old 'significant_at_005' (ALL instances x15-adjusted significant AND
                # overall significant) showed overall p=6.8e-12 beside 'false' -> was removed.
                "overall_significant_at_005_after_correction":
                    gpu["overall_pvalue_adjusted"] < 0.05,
                "instances_significant_at_005_after_x15_correction":
                    f"{len(per_sig_adj)}/{n_inst}"
                    + (f" ({', '.join(sorted(per_sig_adj))})" if per_sig_adj else ""),
                "instances_significant_at_005_uncorrected":
                    f"{len(per_sig_raw)}/{n_inst}",
            },
            "per_instance": {
                i: {"p": t["p"], "p_adjusted": t["p_adjusted"],
                    "n_pairs": t["n_pairs"]}
                for i, t in gpu["per_instance"].items()
            },
            # superset: per-instance tests of the other factors
            "per_factor_detail": {
                "fsr_v2_vs_v0_stability": fsr,
                "heuristic_v3_vs_v0_volume": heur,
            },
        },
        "metrics": {
            "GPU_acceleration_pvalue": f"{gpu['overall_pvalue']:.3g}",
            "FSR_constraint_pvalue": f"{fsr['overall_pvalue']:.3g}",
            "search_heuristic_pvalue": f"{heur['overall_pvalue']:.3g}",
            "bonferroni_adjusted_GPU": f"{gpu['overall_pvalue_adjusted']:.3g}",
        },
    }

    # --- stdout summary (to the log) ---
    print("=== Gate 3.4 statistical summary ===")
    print(f"HEADLINE improvement (V0 vs V3 first-fit): {improvement_pct:+.2f}%")
    print(f"V0 vs V1 (GPU vs CPU): {improvement_pct_v0v1:+.2f}%  "
          f"(instance-mean {statistics.mean(per_inst_impr.values()):+.2f}%)")
    print(f"speedup: {speedup:g}  [{speedup_source}]")
    print(f"GPU   : p_overall={gpu['overall_pvalue']:.3g} "
          f"(adj {gpu['overall_pvalue_adjusted']:.3g})  "
          f"mean V0={gpu['mean_a']/1e6:.1f}M vs V1={gpu['mean_b']/1e6:.1f}M cm3")
    print(f"FSR   : p_overall={fsr['overall_pvalue']:.3g}  "
          f"mean V2={fsr['mean_a']:.3f} vs V0={fsr['mean_b']:.3f}")
    print(f"Heur  : p_overall={heur['overall_pvalue']:.3g}  "
          f"mean V0={heur['mean_a']/1e6:.1f}M vs V3={heur['mean_b']/1e6:.1f}M cm3")
    per_sig = sum(1 for t in gpu["per_instance"].values()
                  if t["p_adjusted"] < 0.05)
    print(f"GPU per-instance significant: {per_sig}/{n_inst}")
    return ablation, tests


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", required=True,
                    help="directory containing the V0..V3 sub-directories")
    ap.add_argument("--out-dir", help="Output directory (default: results-dir/derived)")
    ap.add_argument("--instances", help="subset, e.g. BR1,BR2")
    ap.add_argument("--speedup", type=float, required=True,
                    help="computational_speedup_ratio (Phase 5 / Turn 12 value)")
    ap.add_argument("--speedup-source", required=True,
                    help="speedup source text (kagit provenance)")
    ap.add_argument("--campaign", default="gate34 resume2 (2026-10-08)",
                    help="provenance: campaign note")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    instances = ([i.strip() for i in args.instances.split(",")]
                 if args.instances else ALL_INSTANCES)

    runs = load_runs(results_dir, instances)
    missing = missing_runs(runs, instances)
    if missing:
        print(f"MISSING RUNS ({len(missing)}):", file=sys.stderr)
        for m in missing[:30]:
            print(f"  {m}", file=sys.stderr)
        if len(missing) > 30:
            print(f"  ... +{len(missing) - 30} more", file=sys.stderr)
        raise SystemExit(
            "No runs for selected instances -- derivation NOT RUN "
            "(15/15 full expected at campaign end).")

    provenance = {
        "campaign": args.campaign,
        "gpu_binary_md5_prefix": "8bc7debe",
        "cpu_binary_md5_prefix": "6ccf554f",
        "shared_service_condition": "OPEN (fixed condition)",
        "v1_partial_note": ("V1's 60 runs from the 2026-10-04 campaign "
                            "(same CPU binary 6ccf554f -- valid); the remaining 120 runs are from "
                            "resume2 (2026-10-08)"),
    }

    ablation, tests = derive(runs, instances, args.speedup,
                             args.speedup_source, provenance)
    for name, obj in (("ablation_summary.json", ablation),
                      ("statistical_tests.json", tests)):
        p = out_dir / name
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        print(f"WROTE {p}")


if __name__ == "__main__":
    main()
