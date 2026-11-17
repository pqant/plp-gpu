#!/usr/bin/env python3
"""cp-163 m2-pilot aggregation (M2_BRIEF.md): lateral arms vs arm A (eps 0.1)
restricted to the BR1 subset.

Pre-registered gate: ALIVE = mean m2 <= 20.7 AND mean fill >= 82.5 AND mean
m1 >= 1.50 AND C3 violations == 0 (checked separately by fsr_report).
n_passes drop beyond -30 % vs base voids the arm. Usage:
    python aggregate_m2_pilot.py D1_w2_4
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'blockproof'))
from m1_metric import read_container  # noqa: E402

ARM = sys.argv[1]
BASE = os.path.dirname(os.path.abspath(__file__))
ARM_DIR = os.path.join(BASE, 'results_m2', ARM)
REF_DIR = os.path.join(BASE, 'results_fill', 'A_eps01')  # arm A, filter BR1
INST = os.path.join(BASE, '..', 'data', 'instances_full')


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


def main():
    print(f'arm dir {ARM_DIR}: {len(glob.glob(os.path.join(ARM_DIR, "*.json")))} files')
    arm = summarize(ARM_DIR)
    base = summarize(REF_DIR, br1_only=True)
    if not arm or not base:
        print('!! missing rows, abort')
        sys.exit(1)
    print(f'{"metric":<8}{"arm":>10}{"armA-BR1":>10}{"delta":>10}')
    for k in ('n', 'm1', 'm2', 'fill', 'npass'):
        print(f'{k:<8}{arm[k]:>10.3f}{base[k]:>10.3f}{arm[k] - base[k]:>+10.3f}')
    alive = (arm['m2'] <= 20.7 and arm['fill'] >= 82.5 and arm['m1'] >= 1.50)
    void = arm['npass'] < base['npass'] * 0.70
    print(f"GATE m2 {arm['m2']:.1f} <= 20.7 & fill {arm['fill']:.2f} >= 82.5 "
          f"& m1 {arm['m1']:.3f} >= 1.50 ? -> "
          f"{'ALIVE' if alive else 'DEAD'} (C3 violations checked by fsr_report)")
    if void:
        print(f"VOID GUARD: n_passes {arm['npass']:.0f} < 70% of {base['npass']:.0f} "
              f"-> arm VOID (throughput-confounded)")


if __name__ == '__main__':
    main()
