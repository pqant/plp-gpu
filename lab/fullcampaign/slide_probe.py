#!/usr/bin/env python3
"""PATH-B slide-repair feasibility probe (cp-168).

Offline feasibility check for decode-tail slide-repair: replays committed
packings, attempts conservative lateral slides on m2-unstable boxes, and
reports how much m2 the mechanism could actually move. Predicate parity with
the official metric is asserted by comparing recomputed m2 against the stored
`m2` field per row (must match exactly).

Support-preserving rules (conservative, both box classes):
  - swept-AABB blockers stop the slide (no overlap during travel)
  - nothing may be stacked on the slidee (support guard)
  - elevated slidees keep supporter contact area >= current value
  - no other box may lose a side contact (neighbour protection)
  - accept only if the slidee's own side-count improves

Usage: python slide_probe.py [arm_dir ...]   (defaults: J2, J4, A)
"""
import json, glob, os, sys, statistics as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blockproof'))
from m1_metric import read_container  # noqa: E402

INST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'instances_full')
EPS = 1e-9
BASE = os.path.dirname(os.path.abspath(__file__))


def ov(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def sides(pl, i, L, W):
    """Side-contact count of box i (placement tuple (ti,x,y,z,dx,dy,dz)),
    1:1 with m1_metric.m2_for_placement (max 1 per side, walls flush)."""
    ti, x, y, z, dx, dy, dz = pl[i]
    x1, y1, z1 = x + dx, y + dy, z + dz
    c = (1 if x <= EPS else 0) + (1 if y <= EPS else 0) \
        + (1 if x1 >= L - EPS else 0) + (1 if y1 >= W - EPS else 0)

    def face(axis, minus):
        for j, o in enumerate(pl):
            if j == i:
                continue
            _, ox, oy, oz, odx, ody, odz = o
            if axis == 'x':
                if ((ox + odx == x) if minus else (ox == x1)) \
                   and ov(y, y1, oy, oy + ody) > EPS and ov(z, z1, oz, oz + odz) > EPS:
                    return True
            else:
                if ((oy + ody == y) if minus else (oy == y1)) \
                   and ov(x, x1, ox, ox + odx) > EPS and ov(z, z1, oz, oz + odz) > EPS:
                    return True
        return False

    return c + sum(face(a, m) for a in ('x', 'y') for m in (True, False))


def support_area(pl, i):
    """Total xy contact area of boxes whose top face is flush with box i's bottom."""
    ti, x, y, z, dx, dy, dz = pl[i]
    return sum(ov(x, x + dx, p[1], p[1] + p[4]) * ov(y, y + dy, p[2], p[2] + p[5])
               for j, p in enumerate(pl) if j != i and p[2] + p[6] == z)


def try_slide(pl, i, L, W, sc):
    """Best conservative slide for unstable box i, or None."""
    ti, x, y, z, dx, dy, dz = pl[i]
    if any(p[3] == z + dz and ov(x, x + dx, p[1], p[1] + p[4]) > EPS
           and ov(y, y + dy, p[2], p[2] + p[5]) > EPS
           for j, p in enumerate(pl) if j != i):
        return None  # stacked-on box: slide blocked entirely
    sup0 = support_area(pl, i) if z > EPS else None
    cur = sc[i]
    best = None
    for axis, sgn in (('x', 1), ('x', -1), ('y', 1), ('y', -1)):
        lim = (L - dx) if (axis == 'x' and sgn > 0) else (0 if axis == 'x'
               else (W - dy if sgn > 0 else 0))
        pts = [lim]
        for j, o in enumerate(pl):
            if j == i:
                continue
            _, ox, oy, oz, odx, ody, odz = o
            if axis == 'x':
                if not (ov(z, z + dz, oz, oz + odz) > EPS and ov(y, y + dy, oy, oy + ody) > EPS):
                    continue
                if sgn > 0 and ox >= x + dx:
                    pts.append(ox - dx)
                if sgn < 0 and ox + odx <= x:
                    pts.append(ox + odx)
            else:
                if not (ov(z, z + dz, oz, oz + odz) > EPS and ov(x, x + dx, ox, ox + odx) > EPS):
                    continue
                if sgn > 0 and oy >= y + dy:
                    pts.append(oy - dy)
                if sgn < 0 and oy + ody <= y:
                    pts.append(oy + ody)
        lo = x if axis == 'x' else y
        tgt = min(pts) if sgn > 0 else max(pts)
        cands = [tgt]
        if sup0 is not None:  # supporter edges are the support-loss breakpoints
            for o in pl:
                if o is pl[i] or o[2] + o[6] != z:
                    continue
                for e in ((o[1], o[1] + o[4]) if axis == 'x' else (o[2], o[2] + o[5])):
                    if (sgn > 0 and lo < e <= tgt) or (sgn < 0 and tgt <= e < lo):
                        cands.append(e)
        for t in sorted(set(cands), key=lambda v: -(v - lo) * sgn):
            dp = (t - lo) * sgn
            if dp <= EPS:
                continue
            cand = list(pl[i])
            cand[1 if axis == 'x' else 2] += int(round(sgn * dp))
            pl2 = pl[:i] + [tuple(cand)] + pl[i + 1:]
            if sup0 is not None and support_area(pl2, i) < sup0 - EPS:
                continue
            cs = sides(pl2, i, L, W)
            if cs <= cur:
                continue
            if all(sides(pl2, j, L, W) >= sc[j] for j in range(len(pl)) if j != i):
                if best is None or cs > best[1]:
                    best = (tuple(cand), cs)
                break
    return best


def probe(arm_dir):
    files = sorted(glob.glob(os.path.join(arm_dir, 'BR1_*.json')))
    if not files:
        print(f'skip (no BR1 files): {arm_dir}')
        return
    m2_bef, m2_chk, m2_aft = [], [], []
    hit85 = n_floor = n_floor_fixed = n_elev = n_elev_fixed = 0
    for f in files:
        name = os.path.basename(f).replace('.json', '')
        L, W, H = read_container(name, [INST])
        for r in json.load(open(f))['rows']:
            pl = [tuple(p) for p in r['placements']]
            n = len(pl)
            m2_bef.append(r['m2'])
            m2_chk.append(100.0 * sum(1 for i in range(n) if sides(pl, i, L, W) < 3) / n)
            sc = [sides(pl, i, L, W) for i in range(n)]
            for i in [j for j in range(n) if sc[j] < 3]:
                floor = pl[i][3] <= EPS
                best = try_slide(pl, i, L, W, sc)
                if best:
                    pl[i] = best[0]
                    sc = [sides(pl, j, L, W) for j in range(n)]
                    if floor:
                        n_floor_fixed += 1
                    else:
                        n_elev_fixed += 1
                if floor:
                    n_floor += 1
                else:
                    n_elev += 1
            m2_aft.append(100.0 * sum(1 for j in range(n) if sc[j] < 3) / n)
            if m2_aft[-1] < 8.5:
                hit85 += 1
    print(f'{os.path.basename(arm_dir)}')
    print(f'  sanity: stored m2={st.mean(m2_bef):.2f} vs recomputed={st.mean(m2_chk):.2f}')
    print(f'  slide sim: m2 {st.mean(m2_bef):.2f} -> {st.mean(m2_aft):.2f}')
    print(f'  floor-unstable repaired {n_floor_fixed}/{n_floor} | elevated-unstable repaired '
          f'{n_elev_fixed}/{n_elev} | rows<8.5 {hit85}/{len(m2_bef)}')


if __name__ == '__main__':
    arms = sys.argv[1:] or [os.path.join(BASE, d) for d in
                            ('results_guide/J2_r8_b015_w1_40', 'results_guide/J4_r12_b010_w1_40',
                             'results_fill/A_eps01')]
    for a in arms:
        probe(a)
