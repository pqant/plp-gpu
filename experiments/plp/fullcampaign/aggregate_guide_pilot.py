#!/usr/bin/env python3
"""cp-166 program I PATH-A guided-rows pilot aggregation (PATHA_BRIEF.md).

Pre-registered gate (means over 300 packings/arm):
  GATE-KEEP: mean fill >= 82.5 AND mean m1 >= 1.877 AND C3 == 0 (C3 checked
             separately via fsr_report.py)
  ALIVE:     keep AND mean m2 <= 12.0  (3.0-drop convention vs D1 15.07)
  THROUGHPUT FLOOR: mean n_passes >= 7040 (arm A level) -- below it the guided
             pool is too thin and the arm is VOID (guidance cost must stay
             in the pick phase).
  INFORMATIVE (not a gate): mean m2_pool_min and m1_pool_max over all 12
             device rows per instance. S1 within-band m2_pool_min level ~14.8
             (SEL_BRIEF VERDICT); an ALIVE arm must sit below it, and all-DEAD
             arms with a clear poolmin drop route to a retune pre-registration
             (guidance works, band/weights bind), all-DEAD + flat pool routes
             to PATH-B as a needs-human cost decision.
Target of record (NOT a pilot gate): m2 <= 8.50 AND m1 >= 2.02 (HBal BR1
class-matched), claimable only after the 1500-instance re-campaign.

Usage:
    python aggregate_guide_pilot.py           # all four arms + frontier
    python aggregate_guide_pilot.py G1_rows4_eps_b005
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
ARMS = ['G1_rows4_eps_b005', 'G2_rows4_all_b005',
        'G3_rows8_eps_b005', 'G4_rows4_eps_b010']
NPASS_FLOOR = 7040
S1_POOLMIN_REF = 14.8  # S1 within-band m2_pool_min level (SEL_BRIEF VERDICT)


def summarize(d):
    """Mean metrics over all row entries plus per-instance pool extremes."""
    rows = []
    pool_min_m2 = []   # per instance: min m2 over the K device rows
    pool_max_m1 = []   # per instance: max m1_pool_max (fallback m1) over rows
    for p in sorted(glob.glob(os.path.join(d, '*.json'))):
        name = os.path.basename(p)
        name = name.split('_s')[0] if '_s' in name else name[:-5]
        dd = json.load(open(p))
        rs = dd.get('rows', [dd])
        try:
            L, W, H = read_container(name, [INST])
        except Exception as e:  # missing instance -> skip loudly
            print(f'!! container read failed for {name}: {e}')
            continue
        V = L * W * H
        vals = []
        for r in rs:
            if 'volume_cm3' not in r:
                continue
            vals.append((r.get('m1', 0.0), r.get('m2', 0.0),
                         100.0 * r['volume_cm3'] / V, r.get('n_passes', 0)))
        if not vals:
            continue
        rows.extend(vals)
        pool_min_m2.append(min(v[1] for v in vals))
        pool_max_m1.append(max(r.get('m1_pool_max') or r.get('m1', 0.0)
                               for r in rs if 'volume_cm3' in r))
    if not rows:
        return None
    n = len(rows)
    return {
        'n': n,
        'm1': sum(r[0] for r in rows) / n,
        'm2': sum(r[1] for r in rows) / n,
        'fill': sum(r[2] for r in rows) / n,
        'npass': sum(r[3] for r in rows) / n,
        'm2_pool_min': sum(pool_min_m2) / len(pool_min_m2) if pool_min_m2 else None,
        'm1_pool_max': sum(pool_max_m1) / len(pool_max_m1) if pool_max_m1 else None,
    }


def verdict(arm):
    keep = arm['fill'] >= 82.5 and arm['m1'] >= 1.877
    alive = keep and arm['m2'] <= 12.0
    void = arm['npass'] < NPASS_FLOOR
    return keep, alive, void


def report(arm_name, base):
    arm_dir = os.path.join(BASE, 'results_guide', arm_name)
    n_files = len(glob.glob(os.path.join(arm_dir, '*.json')))
    arm = summarize(arm_dir)
    if not arm:
        print(f'!! arm {arm_name}: no rows ({n_files} files) -- MISSING RESULTS')
        return None
    keep, alive, void = verdict(arm)
    status = 'VOID' if void else ('ALIVE' if alive else ('DEAD(keep)' if keep else 'DEAD'))
    print(f'\n=== {arm_name} ({n_files} files, {arm["n"]} packings) ===')
    print(f'{"metric":<12}{"arm":>10}{"armA-BR1":>10}{"delta":>10}')
    for k in ('n', 'm1', 'm2', 'fill', 'npass'):
        print(f'{k:<12}{arm[k]:>10.3f}{base[k]:>10.3f}{arm[k] - base[k]:>+10.3f}')
    print(f'{"m2_pool_min":<12}{arm["m2_pool_min"]:>10.3f}{"(S1 ~14.8)":>10}')
    print(f'{"m1_pool_max":<12}{arm["m1_pool_max"]:>10.3f}')
    print(f'GATE keep: fill {arm["fill"]:.2f} >= 82.5 & m1 {arm["m1"]:.3f} >= 1.877 '
          f'-> {"KEEP" if keep else "FAIL"} | ALIVE m2 {arm["m2"]:.2f} <= 12.0 '
          f'-> {"ALIVE" if alive else "DEAD"} (C3 via fsr_report)')
    if void:
        print(f'VOID FLOOR: n_passes {arm["npass"]:.0f} < {NPASS_FLOOR} '
              f'-> arm VOID (guided pool too thin)')
    return {'name': arm_name, 'arm': arm, 'keep': keep, 'alive': alive,
            'void': void, 'status': status}


def main():
    base = summarize(REF_DIR)
    if not base:
        print('!! missing base rows (results_fill/A_eps01), abort')
        sys.exit(1)
    arms = sys.argv[1:] or ARMS
    results = [r for a in arms if (r := report(a, base))]
    if len(results) > 1:
        print('\n=== frontier (fill, m1, m2, pool) -- ALL arms, pre-registered report ===')
        print(f'{"arm":<20}{"fill":>8}{"m1":>8}{"m2":>8}{"npass":>8}'
              f'{"m2poolmin":>11}{"m1poolmax":>11}  verdict')
        for r in results:
            a = r['arm']
            print(f'{r["name"]:<20}{a["fill"]:>8.2f}{a["m1"]:>8.3f}{a["m2"]:>8.2f}'
                  f'{a["npass"]:>8.0f}{a["m2_pool_min"]:>11.3f}{a["m1_pool_max"]:>11.3f}'
                  f'  {r["status"]}')
        alive = [r for r in results if r['alive'] and not r['void']]
        if alive:
            best = min(alive, key=lambda r: r['arm']['m2'])
            print(f'\nBEST ALIVE: {best["name"]} (m2 {best["arm"]["m2"]:.2f}) '
                  f'-> re-campaign proposal; needs-human GO required (GPU day)')
        else:
            pools = [r['arm']['m2_pool_min'] for r in results]
            dropped = [p for p in pools if p is not None and p < S1_POOLMIN_REF - 0.5]
            if dropped:
                print(f'\nNO ALIVE ARM but m2_pool_min dropped vs S1 ~{S1_POOLMIN_REF} '
                      f'(min {min(dropped):.2f}) -> guidance grows the pool; band/'
                      f'weights bind -> ONE retune pre-registration (new brief)')
            else:
                print('\nNO ALIVE ARM and m2_pool_min flat vs S1 ~'
                      f'{S1_POOLMIN_REF} -> guidance did not grow the pool -> '
                      'PATH-B slide repair is a needs-human cost decision')


if __name__ == '__main__':
    main()
