#!/usr/bin/env python3
"""cp-161 mini-pilot aggregation: lock(1,1) arm vs results_stab/w4 baseline.

Pre-registered gate (INTERLOCK_BRIEF.md): PASS = mean m1_pool_max over the
900 packings > 2.3. Secondary (report): achieved m1 vs 1.672, fill vs 80.50,
m2, n_passes. Fill guard: mean fill < 79.5 -> (2,1) once.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'blockproof'))
from m1_metric import read_container  # noqa: E402

ARM = sys.argv[1] if len(sys.argv) > 1 else 'w4_s1_l1'
BASE = os.path.dirname(os.path.abspath(__file__))
ARM_DIR = os.path.join(BASE, 'results_lock', ARM)
W4_DIR = os.path.join(BASE, 'results_stab', 'w4')
INST = os.path.join(BASE, '..', 'data', 'instances_full')


def summarize(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, '*.json'))):
        name = os.path.basename(p)[:-5]
        dd = json.load(open(p))
        rs = dd.get('rows', [dd])
        try:
            L, W, H = read_container(name, [INST])
        except Exception as e:  # missing instance -> skip loudly
            print(f'!! container read failed for {name}: {e}')
            continue
        V = L * W * H
        for r in rs:
            if 'm1_pool_max' not in r:
                continue
            rows.append((r['m1'], r['m2'], r['m1_pool_max'],
                         100.0 * r['volume_cm3'] / V, r.get('n_passes', 0)))
    if not rows:
        return None
    n = len(rows)
    return dict(n=n, m1=sum(x[0] for x in rows) / n, m2=sum(x[1] for x in rows) / n,
                pm=sum(x[2] for x in rows) / n, fill=sum(x[3] for x in rows) / n,
                npass=sum(x[4] for x in rows) / n)


def main():
    files = glob.glob(os.path.join(ARM_DIR, '*.json'))
    print(f'arm dir {ARM_DIR}: {len(files)} files (expect 75)')
    a = summarize(ARM_DIR)
    b = summarize(W4_DIR)
    if not a:
        print('ARM EMPTY')
        return 1
    print(f'{"metric":<12} {"lock":>10} {"w4 base":>10} {"delta":>10}')
    for k, fmt in (('n', '{:d}'), ('m1', '{:.3f}'), ('m2', '{:.1f}'),
                   ('pm', '{:.3f}'), ('fill', '{:.2f}'), ('npass', '{:.0f}')):
        dl = a[k] - b[k] if b else float('nan')
        print(f'{k:<12} {fmt.format(a[k]):>10} '
              f'{fmt.format(b[k]) if b else "-":>10} {dl:>+10.3f}')
    verdict = 'PASS' if a['pm'] > 2.3 else 'FAIL'
    print(f'GATE mean m1_pool_max {a["pm"]:.3f} > 2.3 ? -> {verdict}')
    guard = 'TRIGGERED -> try (2,1) once' if a['fill'] < 79.5 else 'ok'
    print(f'FILL GUARD mean fill {a["fill"]:.2f} >= 79.5 ? -> {guard}')
    return 0


sys.exit(main())
