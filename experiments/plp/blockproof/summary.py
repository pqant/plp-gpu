#!/usr/bin/env python3
"""Block-proof summary + pre-defined bar verdict (see BRIEF.md).

Usage: packages/paper-forge/.venv/bin/python summary.py
Reads ${RESULTS:-results}/BR{n}_050_s{seed}.json (RunResult schema), prints per-instance
12-seed mean/best fill vs the V0 baseline, then PASS/PARTIAL/FAIL per the bar
defined BEFORE the run:
  PASS    : mean fill >= 88% on ALL of BR1-3
  FAIL    : best-seed fill < 86% on all three
  PARTIAL : otherwise (report findings, human decides)
"""
import glob
import json
import os
import sys

PALLET = 30089620  # 587 x 233 x 220 (data/instances provenance-verified)
V0_MEAN = {1: 84.02, 2: 84.22, 3: 81.45}  # campaign 12-seed mean (tab:main)
V0_BEST = {1: 85.71, 2: 84.75, 3: 82.07}  # campaign per-instance best seed
INSTANCES = (1, 2, 3)


def main() -> int:
    rows = {}
    for b in INSTANCES:
        files = sorted(glob.glob(f"{os.environ.get('RESULTS', 'results')}/BR{b}_050_s*.json"))
        if not files:
            print(f"BR{b}: no runs yet")
            continue
        fills, fb, passes, scores = [], 0, [], []
        for f in files:
            d = json.load(open(f))
            fills.append(d["volume_cm3"] / PALLET * 100)
            fb += 1 if d["fallback"] else 0
            passes.append(d["n_passes"])
            scores.append(d["stability_score"])
        mean = sum(fills) / len(fills)
        best = max(fills)
        rows[b] = (mean, best)
        print(
            f"BR{b}: n={len(fills)} | mean={mean:.2f}% best={best:.2f}% | "
            f"fb={fb}/{len(fills)} | passes {min(passes)}-{max(passes)} | "
            f"best score={max(scores):.4f} | V0 mean={V0_MEAN[b]:.2f}% "
            f"best={V0_BEST[b]:.2f}%"
        )

    if len(rows) != len(INSTANCES):
        print("STATUS: incomplete runs -- bar needs 3x12")
        return 1

    means = [rows[b][0] for b in INSTANCES]
    bests = [rows[b][1] for b in INSTANCES]
    if all(m >= 88.0 for m in means):
        verdict = "PASS (12-seed mean >= 88% on all three) -> transition phase for approval"
    elif all(x < 86.0 for x in bests):
        verdict = "FAIL (best seed < 86% on all three) -> drop the block approach"
    else:
        verdict = "PARTIAL -> report findings, human decides"
    print(f"\nBAR VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
