#!/usr/bin/env python3
"""cp-165 program H selection-band pilot aggregation (SEL_BRIEF.md).

Pre-registered gate (means over 300 packings/arm):
  GATE-KEEP: mean fill >= 82.5 AND mean m1 >= 1.877 (C3 checked by fsr_report)
  ALIVE:     keep AND mean m2 <= 12.0  (3.0-drop convention vs D1 15.07)
  VOID:      mean n_passes outside [7040, 9312] (v4 arm A range) -- selection
             must not touch pass generation; drift flags a bug, voids the arm.
Target of record (NOT a pilot gate): m2 <= 8.50 AND m1 >= 2.02 (HBal BR1
class-matched), claimable only after the 1500-instance re-campaign.

Usage:
    python aggregate_sel_pilot.py            # all four arms + frontier
    python aggregate_sel_pilot.py S1_band_005_w4
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'blockproof'))
from m1_metric import read_container  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE, 'results_fill', 'A_eps01')  # arm A, filter BR1
INST = os.path.join(BASE, '..', 'data', 'instances_full')
ARMS = ['S1_band_005_w4', 'S2_band_010_w4', 'S3_band_005_w40', 'S4_band_005_bal']
NPASS_LO, NPASS_HI = 7040, 9312


def summarize(d, br1_only=False):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, '*.json'))):
        bn = os.path.basename(p)
        if br1_only and not bn.startswith('BR1_'):
            continue
        name = bn.split('_s')[0] if '_s' in bn else bn[:-5]
        dd = json.load(open(p))
        rs = dd.get('rows', [dd])
        try:
            L, W, H = read_container(name, [INST])
        except Exception as e:  # missing instance -> skip loudly
            print(f'!! container read failed for {name}: {e}')
            continue
        V = L * W * H
        for r in rs:
            if 'volume_cm3' not in r:
                continue
            rows.append((r.get('m1', 0.0), r.get('m2', 0.0),
                         100.0 * r['volume_cm3'] / V, r.get('n_passes', 0)))
    if not rows:
        return None
    n = len(rows)
    return {
        'n': n,
        'm1': sum(r[0] for r in rows) / n,
        'm2': sum(r[1] for r in rows) / n,
        'fill': sum(r[2] for r in rows) / n,
        'npass': sum(r[3] for r in rows) / n,
    }


def verdict(arm, base):
    keep = arm['fill'] >= 82.5 and arm['m1'] >= 1.877
    alive = keep and arm['m2'] <= 12.0
    void = not (NPASS_LO <= arm['npass'] <= NPASS_HI)
    return keep, alive, void


def report(arm_name, base):
    arm_dir = os.path.join(BASE, 'results_sel', arm_name)
    n_files = len(glob.glob(os.path.join(arm_dir, '*.json')))
    arm = summarize(arm_dir)
    if not arm:
        print(f'!! arm {arm_name}: no rows ({n_files} files) -- MISSING RESULTS')
        return None
    keep, alive, void = verdict(arm, base)
    status = 'VOID' if void else ('ALIVE' if alive else ('DEAD(keep)' if keep else 'DEAD'))
    print(f'\n=== {arm_name} ({n_files} files, {arm["n"]} packings) ===')
    print(f'{"metric":<8}{"arm":>10}{"armA-BR1":>10}{"delta":>10}')
    for k in ('n', 'm1', 'm2', 'fill', 'npass'):
        print(f'{k:<8}{arm[k]:>10.3f}{base[k]:>10.3f}{arm[k] - base[k]:>+10.3f}')
    print(f'GATE keep: fill {arm["fill"]:.2f} >= 82.5 & m1 {arm["m1"]:.3f} >= 1.877 '
          f'-> {"KEEP" if keep else "FAIL"} | ALIVE m2 {arm["m2"]:.2f} <= 12.0 '
          f'-> {"ALIVE" if alive else "DEAD"} (C3 via fsr_report)')
    if void:
        print(f'VOID GUARD: n_passes {arm["npass"]:.0f} outside [{NPASS_LO}, {NPASS_HI}] '
              f'-> arm VOID (pass generation must not drift)')
    return {'name': arm_name, 'arm': arm, 'keep': keep, 'alive': alive, 'void': void}


def main():
    base = summarize(REF_DIR, br1_only=True)
    if not base:
        print('!! missing base rows (results_fill/A_eps01 BR1), abort')
        sys.exit(1)
    arms = sys.argv[1:] or ARMS
    results = [r for a in arms if (r := report(a, base))]
    if len(results) > 1:
        print('\n=== frontier (fill, m1, m2) -- ALL arms, pre-registered report ===')
        print(f'{"arm":<18}{"fill":>8}{"m1":>8}{"m2":>8}{"npass":>8}  verdict')
        for r in results:
            a = r['arm']
            v = 'VOID' if r['void'] else ('ALIVE' if r['alive'] else 'DEAD')
            print(f'{r["name"]:<18}{a["fill"]:>8.2f}{a["m1"]:>8.3f}{a["m2"]:>8.2f}'
                  f'{a["npass"]:>8.0f}  {v}')
        alive = [r for r in results if r['alive'] and not r['void']]
        if alive:
            best = min(alive, key=lambda r: r['arm']['m2'])
            print(f'\nBEST ALIVE: {best["name"]} (m2 {best["arm"]["m2"]:.2f}) '
                  f'-> re-campaign proposal; needs-human GO required')
        else:
            print('\nNO ALIVE ARM -> SEL exhausted; PATH-A next pre-registration')


if __name__ == '__main__':
    main()
