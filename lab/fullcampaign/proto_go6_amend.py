#!/usr/bin/env python3
"""GO6 PRE-G1 amendment prototype (research measurement tool; NOT the locked
repair binary). Measures whether the frozen single-box same-plane relocation
neighborhood (measured 0 improving of 42 movable on BR1_002/A5, GO6_BRIEF
PRE-G1 section) is repaired by two amendment move classes that preserve the
engine invariants (box multiset, 100% support of every elevated box, bounds,
no box-box overlap):

  COLUMN: a base box and every box resting (transitively) on it translate
          rigidly by (dx,dy); the carried load moves with its carrier, so
          full support only has to be re-verified inside the column at the
          destination.
  SWAP:   two same-plane boxes exchange footprints; each box's carried
          column translates with it.

Frozen acceptance (mirrors plp_repair.cpp): lexicographic strict improvement
on (m1 up, else m2_bad down), EPS = 1e-9; candidate cap 256 per base in
(x,y)-ascending order; the greedy mirrors the C++ pass loop (per base in
frozen order (z desc, y asc, x asc, item_type asc) best-improvement applied
immediately, then same-plane pairs (z asc, i asc, j asc); 8-pass cap).

Metrics mirror plp_repair.cpp State (== plp::m1_std / plp::m2_pct via the
frozen drift asserts). The final state is independently re-validated
(O(n^2) bounds + pairwise overlap + full support) and C3-checked with the
frozen select_go5.c3_violations predicate (TAU = 0.5).

Usage:
    python proto_go6_amend.py [--arms A2,A5,A6] [--count 10] \
        [--out logs/proto_go6_amend.jsonl] [--workers 10] [--single INST ARM]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from itertools import combinations
from multiprocessing import Pool

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from select_go5 import c3_violations  # frozen C3 predicate (TAU = 0.5)

INST_DIR = os.path.join(BASE, "..", "data", "instances_full")
EPS = 1e-9
M1_TARGET = 2.02
M2_TARGET = 8.50
CAND_CAP = 256
MAX_PASSES = 8
CELL = 64  # uniform xy grid cell for overlap pre-filter (same as C++)

# box tuple layout: (x, y, z, w, d, h, ti)
BX, BY, BZ, BW, BD, BH, BTI = range(7)


def ov(a0, a1, b0, b1):
    v = min(a1, b1) - max(a0, b0)
    return v if v > 0 else 0


def load_instance(path):
    with open(path) as f:
        lines = [ln.split() for ln in f if ln.split()]
    L, W, H = (int(v) for v in lines[2][:3])
    return L, W, H


def load_boxes(src_json):
    with open(src_json) as f:
        d = json.load(f)
    boxes = [(p[1], p[2], p[3], p[4], p[5], p[6], p[0]) for p in d["placements"]]
    return boxes, d


class State:
    """Mirror of plp_repair.cpp State with side dicts for the frozen m2."""

    def __init__(self, boxes, L, W, H):
        self.b = list(boxes)
        self.L, self.W, self.H = L, W, H
        self.n = len(self.b)
        self.by_top = defaultdict(set)
        self.by_bot = defaultdict(set)
        self.sx0 = defaultdict(set)
        self.sx1 = defaultdict(set)
        self.sy0 = defaultdict(set)
        self.sy1 = defaultdict(set)
        self.grid = defaultdict(set)
        for i, p in enumerate(self.b):
            x, y, z, w, d, h, _ = p
            self.by_top[z + h].add(i)
            self.by_bot[z].add(i)
            self.sx0[x].add(i)
            self.sx1[x + w].add(i)
            self.sy0[y].add(i)
            self.sy1[y + d].add(i)
            for cx in range(x // CELL, (x + w - 1) // CELL + 1):
                for cy in range(y // CELL, (y + d - 1) // CELL + 1):
                    self.grid[(cx, cy)].add(i)
        self.sup = [0] * self.n
        self.contacts = [0] * self.n
        self.total = 0
        self.cnt = 0
        self.bad = 0
        for i, p in enumerate(self.b):
            x, y, z, w, d, h, _ = p
            if z > 0:
                self.sup[i] = self.sup_count(i, x, y, z, w, d, (), ())
                self.total += self.sup[i]
                self.cnt += 1
            self.contacts[i] = self.contacts_at(i, x, y, z, w, d, h, (), ())
            if self.contacts[i] < 3:
                self.bad += 1

    @property
    def m1(self):
        return self.total / self.cnt if self.cnt else 0.0

    # ---- frozen predicate helpers (removed = ids absent at old pos,
    # extras = (id,x,y,z,w,d,h) present at new pos) ------------------------
    def sup_count(self, i, x, y, z, w, d, removed, extras):
        if z == 0:
            return 0
        b = self.b
        c = 0
        for j in self.by_top.get(z, ()):
            if j == i or j in removed:
                continue
            ox, oy, oz, ow, od, oh, _ = b[j]
            if ov(x, x + w, ox, ox + ow) > 0 and ov(y, y + d, oy, oy + od) > 0:
                c += 1
        for (j, nx, ny, nz, nw, nd, nh) in extras:
            if j == i or nz + nh != z:
                continue
            if ov(x, x + w, nx, nx + nw) > 0 and ov(y, y + d, ny, ny + nd) > 0:
                c += 1
        return c

    def support_area(self, i, x, y, z, w, d, removed, extras):
        """xy support area under footprint (x,y,w,d) at plane z."""
        if z == 0:
            return w * d
        b = self.b
        area = 0
        for j in self.by_top.get(z, ()):
            if j == i or j in removed:
                continue
            ox, oy, oz, ow, od, oh, _ = b[j]
            a = ov(x, x + w, ox, ox + ow) * ov(y, y + d, oy, oy + od)
            if a:
                area += a
        for (j, nx, ny, nz, nw, nd, nh) in extras:
            if j == i or nz + nh != z:
                continue
            a = ov(x, x + w, nx, nx + nw) * ov(y, y + d, ny, ny + nd)
            if a:
                area += a
        return area

    def _plane_hit(self, d, plane, x_axis, o_plus, q, skip, removed, extras):
        x, y, z, w, dd, h, _ = q
        for j in d.get(plane, ()):
            if j == skip or j in removed:
                continue
            ox, oy, oz, ow, od, oh, _ = self.b[j]
            lo, hi = (ox, ox + ow) if x_axis else (oy, oy + od)
            if (hi if o_plus else lo) != plane:
                continue
            if x_axis:
                if ov(y, y + dd, oy, oy + od) > 0 and ov(z, z + h, oz, oz + oh) > 0:
                    return True
            else:
                if ov(x, x + w, ox, ox + ow) > 0 and ov(z, z + h, oz, oz + oh) > 0:
                    return True
        for (j, nx, ny, nz, nw, nd, nh) in extras:
            if j == skip:
                continue
            lo, hi = (nx, nx + nw) if x_axis else (ny, ny + nd)
            if (hi if o_plus else lo) != plane:
                continue
            if x_axis:
                if (ov(y, y + dd, ny, ny + nd) > 0 and
                        ov(z, z + h, nz, nz + nh) > 0):
                    return True
            else:
                if (ov(x, x + w, nx, nx + nw) > 0 and
                        ov(z, z + h, nz, nz + nh) > 0):
                    return True
        return False

    def contacts_at(self, i, x, y, z, w, d, h, removed, extras):
        """Frozen mirror of plp_repair.cpp contacts_at (m2 predicate)."""
        c = 0
        if x <= 0:
            c += 1
        if y <= 0:
            c += 1
        if x + w >= self.L:
            c += 1
        if y + d >= self.W:
            c += 1
        q = (x, y, z, w, d, h, 0)
        x1, y1 = x + w, y + d
        if c < 3 and self._plane_hit(self.sx1, x, True, True, q, i, removed, extras):
            c += 1
        if c < 3 and self._plane_hit(self.sx0, x1, True, False, q, i, removed, extras):
            c += 1
        if c < 3 and self._plane_hit(self.sy1, y, False, True, q, i, removed, extras):
            c += 1
        if c < 3 and self._plane_hit(self.sy0, y1, False, False, q, i, removed, extras):
            c += 1
        return c

    def above(self, i):
        x, y, z, w, d, h, _ = self.b[i]
        out = []
        for j in self.by_bot.get(z + h, ()):
            if j == i:
                continue
            ox, oy, oz, ow, od, oh, _ = self.b[j]
            if ov(x, x + w, ox, ox + ow) > 0 and ov(y, y + d, oy, oy + od) > 0:
                out.append(j)
        return out

    def column_of(self, i):
        seen = {i}
        stack = [i]
        while stack:
            for j in self.above(stack.pop()):
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return seen

    # ---- move evaluation (shadow: removed set + extras at new positions) -
    def _overlap_world(self, moved, removed):
        """Any moved box overlapping a non-moved box (grid pre-filter)."""
        b = self.b
        for (j, nx, ny, nz, nw, nd, nh) in moved:
            seen = set()
            for cx in range(nx // CELL, (nx + nw - 1) // CELL + 1):
                for cy in range(ny // CELL, (ny + nd - 1) // CELL + 1):
                    for k in self.grid.get((cx, cy), ()):
                        if k == j or k in removed or k in seen:
                            continue
                        seen.add(k)
                        ox, oy, oz, ow, od, oh, _ = b[k]
                        if (ov(nx, nx + nw, ox, ox + ow) > 0 and
                                ov(ny, ny + nd, oy, oy + od) > 0 and
                                ov(nz, nz + nh, oz, oz + oh) > 0):
                            return True
        # moved-vs-moved (only possible across independent groups)
        for a in range(len(moved)):
            ja, ax, ay, az, aw, ad, ah = moved[a]
            for bm in range(a + 1, len(moved)):
                jb, bx_, by_, bz, bw, bd, bh = moved[bm]
                if jb == ja:
                    continue
                if (ov(ax, ax + aw, bx_, bx_ + bw) > 0 and
                        ov(ay, ay + ad, by_, by_ + bd) > 0 and
                        ov(az, az + ah, bz, bz + bh) > 0):
                    return True
        return False

    def _delta(self, moved, removed):
        """Exact (m1, bad) prediction for placing `moved` (removed absent)."""
        b = self.b
        tot = self.total
        cnt = self.cnt
        for (j, nx, ny, nz, nw, nd, nh) in moved:
            s_old = self.sup[j] if b[j][BZ] > 0 else 0
            s_new = self.sup_count(j, nx, ny, nz, nw, nd, removed, moved)
            tot += s_new - s_old
            cnt += (1 if nz > 0 else 0) - (1 if b[j][BZ] > 0 else 0)
        # (no world-supplier loop: eval_moved rejects any move that lands a
        # moved box under a world box -- support areas are equality-checked)
        m1p = tot / cnt if cnt else 0.0
        # affected m2 set: moved ids + world boxes presenting a face on the
        # old or new side planes of any moved box (mirror of accept_move)
        affected = set(j for (j, *_r) in moved)
        for (j, nx, ny, nz, nw, nd, nh) in moved:
            ox, oy, oz, ow, od, oh, _ = b[j]
            for (dd, pv) in ((self.sx1, ox), (self.sx0, ox + ow),
                             (self.sy1, oy), (self.sy0, oy + od)):
                for k in dd.get(pv, ()):
                    if k not in removed:
                        affected.add(k)
            for (dd, pv) in ((self.sx1, nx), (self.sx0, nx + nw),
                             (self.sy1, ny), (self.sy0, ny + nd)):
                for k in dd.get(pv, ()):
                    if k not in removed:
                        affected.add(k)
        bad = self.bad
        for j in affected:
            if j in removed:
                continue
            before = 1 if self.contacts[j] < 3 else 0
            o = self.b[j]
            after = 1 if self.contacts_at(j, o[BX], o[BY], o[BZ], o[BW], o[BD],
                                          o[BH], removed, moved) < 3 else 0
            bad += after - before
        for mv in moved:
            (j, nx, ny, nz, nw, nd, nh) = mv
            before = 1 if self.contacts[j] < 3 else 0
            after = 1 if self.contacts_at(j, nx, ny, nz, nw, nd, nh,
                                          removed, moved) < 3 else 0
            bad += after - before
        return m1p, bad

    def eval_moved(self, moved, removed):
        """Feasibility + (m1,bad) prediction. None if infeasible."""
        for (j, nx, ny, nz, nw, nd, nh) in moved:
            if (nx < 0 or ny < 0 or nz < 0 or nx + nw > self.L or
                    ny + nd > self.W or nz + nh > self.H):
                return None
        if self._overlap_world(moved, removed):
            return None
        for (j, nx, ny, nz, nw, nd, nh) in moved:
            if self.support_area(j, nx, ny, nz, nw, nd, removed, moved) != nw * nd:
                return None
            # No world box may end up resting on a moved box: such a box is
            # already fully supported by other world boxes (a box resting on
            # a moved box is by definition inside the column), so an extra
            # supporter would push its support area above 100% -- invalid
            # under the frozen equality check (sup_area == w*d).
            for k in self.by_bot.get(nz + nh, ()):
                if k in removed:
                    continue
                ox, oy, oz, ow, od, oh, _ = self.b[k]
                if (ov(nx, nx + nw, ox, ox + ow) > 0 and
                        ov(ny, ny + nd, oy, oy + od) > 0):
                    return None
        return self._delta(moved, removed)

    def apply_moved(self, moved, removed):
        b = self.b
        for (j, nx, ny, nz, nw, nd, nh) in moved:
            old = b[j]
            b[j] = (nx, ny, nz, nw, nd, nh, old[BTI])
        return State(b, self.L, self.W, self.H)

    def order_key_base(self, i):
        x, y, z, w, d, h, ti = self.b[i]
        return (-z, y, x, ti, i)


def candidates_for_base(st, i, col):
    """3D (x,y,z) destinations for the column of base i (base box dims).

    Mirrors the frozen candidate generator: planes z=0 (floor corners +
    floor-box projections) and z=top(q) for every box q (supporter-box
    projections clipped), plus the straight slide/drop (current x,y),
    deduped, (z,x,y)-ascending, capped at CAND_CAP.
    """
    x, y, z, w, d, h, _ = st.b[i]
    cands = set()

    def clip(v, span, mx):
        return max(0, min(v, mx - span))

    planes = {0}
    for q in st.b:
        planes.add(q[BZ] + q[BH])
    for pz in planes:
        if pz + h > st.H:
            continue
        # corner sources: boxes presenting their top at pz (world), else
        # all boxes for the floor plane
        srcs = [j for j in (st.by_top.get(pz, ()) if pz > 0
                            else range(st.n)) if j not in col]
        xs = {0, clip(st.L, w, st.L)}
        ys = {0, clip(st.W, d, st.W)}
        for j in srcs:
            ox, oy, oz, ow, od, oh, _ = st.b[j]
            if pz > 0 or oz == 0:
                xs.add(clip(ox, w, st.L))
                xs.add(clip(ox + ow - w, w, st.L))
                ys.add(clip(oy, d, st.W))
                ys.add(clip(oy + od - d, d, st.W))
        cands.add((pz, clip(x, w, st.L), clip(y, d, st.W)))  # slide/drop
        for cx in xs:
            for cy in ys:
                cands.add((pz, cx, cy))
    out = []
    for (pz, cx, cy) in sorted(cands):  # (z,x,y)-ascending (gravity-first)
        if pz == z and cx == x and cy == y:
            continue
        out.append((cx, cy, pz))
        if len(out) >= CAND_CAP:
            return out
    return out


def col_moves(st, i, col):
    """Yield (feasible, m1p, badp, (cx,cy,cz)) per candidate in frozen order.

    COLUMN: base box and every box resting (transitively) on it translate
    rigidly by (dx,dy,dz); full support re-verified inside the column.
    """
    x, y, z, w, d, h, _ = st.b[i]
    for (cx, cy, cz) in candidates_for_base(st, i, col):
        dx, dy, dz = cx - x, cy - y, cz - z
        moved = []
        for j in col:
            o = st.b[j]
            moved.append((j, o[BX] + dx, o[BY] + dy, o[BZ] + dz,
                          o[BW], o[BD], o[BH]))
        res = st.eval_moved(moved, col)
        if res is None:
            yield (False, 0.0, 0, (cx, cy, cz))
        else:
            yield (True, res[0], res[1], (cx, cy, cz))


def swap_moves(st, i, j, coli, colj):
    """Single deterministic swap (i<->j exchange full positions); each
    box's carried column translates rigidly with it (3D)."""
    bi, bj = st.b[i], st.b[j]
    dx, dy, dz = bj[BX] - bi[BX], bj[BY] - bi[BY], bj[BZ] - bi[BZ]
    if dx == 0 and dy == 0 and dz == 0:
        return
    removed = coli | colj
    moved = []
    for k in coli:
        o = st.b[k]
        moved.append((k, o[BX] + dx, o[BY] + dy, o[BZ] + dz,
                      o[BW], o[BD], o[BH]))
    for k in colj:
        o = st.b[k]
        moved.append((k, o[BX] - dx, o[BY] - dy, o[BZ] - dz,
                      o[BW], o[BD], o[BH]))
    res = st.eval_moved(moved, removed)
    if res is None:
        return
    yield (True, res[0], res[1], (bj[BX], bj[BY], bj[BZ]))


def is_improving(m1p, badp, m1_cur, bad_cur):
    return (m1p > m1_cur + EPS) or (abs(m1p - m1_cur) <= EPS and badp < bad_cur)


def enumerate_moves(st, include_pairs=True):
    """All feasible moves in frozen enumeration order (generators)."""
    n = st.n
    cols = [st.column_of(i) for i in range(n)]
    order = sorted(range(n), key=st.order_key_base)
    for i in order:
        col = cols[i]
        for (feas, m1p, badp, pos) in col_moves(st, i, col):
            if not feas:
                continue
            yield ("col", i, i, pos, m1p, badp)
    if not include_pairs:
        return
    for (i, j) in combinations(range(n), 2):
        coli, colj = cols[i], cols[j]
        if coli & colj:
            continue
        for (feas, m1p, badp, pos) in swap_moves(st, i, j, coli, colj):
            yield ("swap", i, j, pos, m1p, badp)


def measure_and_greedy(boxes, L, W, H):
    """First-state move census + 8-pass best-improvement greedy (C++ mirror)."""
    st = State(boxes, L, W, H)
    census = {"feas_col": 0, "feas_swap": 0, "impr_col": 0, "impr_swap": 0}
    m1_cur, bad_cur = st.m1, st.bad
    for (kind, i, j, pos, m1p, badp) in enumerate_moves(st):
        key = "col" if kind == "col" else "swap"
        census["feas_" + key] += 1
        if is_improving(m1p, badp, m1_cur, bad_cur):
            census["impr_" + key] += 1

    moves = 0
    passes = 0
    target = m1_cur >= M1_TARGET and 100.0 * bad_cur / st.n <= M2_TARGET
    for _ in range(MAX_PASSES):
        if target:
            break
        passes += 1
        accepted = 0
        st = State(st.b, L, W, H)  # refresh trackers after previous accepts
        m1_cur, bad_cur = st.m1, st.bad
        order = sorted(range(st.n), key=st.order_key_base)
        for i in order:
            col = st.column_of(i)  # FRESH: accepts earlier in the pass move boxes
            best = None
            for (feas, m1p, badp, pos) in col_moves(st, i, col):
                if not feas or not is_improving(m1p, badp, m1_cur, bad_cur):
                    continue
                if best is None or m1p > best[1] + EPS or (
                        abs(m1p - best[1]) <= EPS and badp < best[2]):
                    best = (pos, m1p, badp)
            if best is None:
                continue
            cx, cy, cz = best[0]
            ob = st.b[i]
            dx, dy, dz = cx - ob[BX], cy - ob[BY], cz - ob[BZ]
            moved = []
            for k in col:
                o = st.b[k]
                moved.append((k, o[BX] + dx, o[BY] + dy, o[BZ] + dz,
                              o[BW], o[BD], o[BH]))
            st = st.apply_moved(moved, col)
            accepted += 1
            moves += 1
            m1_cur, bad_cur = st.m1, st.bad
            if m1_cur >= M1_TARGET and 100.0 * bad_cur / st.n <= M2_TARGET:
                target = True
                break
        if not target:
            for (i, j) in combinations(range(st.n), 2):
                coli, colj = st.column_of(i), st.column_of(j)
                if coli & colj:
                    continue
                for (feas, m1p, badp, pos) in swap_moves(st, i, j, coli, colj):
                    if is_improving(m1p, badp, m1_cur, bad_cur):
                        bi, bj = st.b[i], st.b[j]
                        dx, dy, dz = (bj[BX] - bi[BX], bj[BY] - bi[BY],
                                      bj[BZ] - bi[BZ])
                        moved = []
                        for k in coli:
                            o = st.b[k]
                            moved.append((k, o[BX] + dx, o[BY] + dy, o[BZ] + dz,
                                          o[BW], o[BD], o[BH]))
                        for k in colj:
                            o = st.b[k]
                            moved.append((k, o[BX] - dx, o[BY] - dy, o[BZ] - dz,
                                          o[BW], o[BD], o[BH]))
                        st = st.apply_moved(moved, coli | colj)
                        accepted += 1
                        moves += 1
                        m1_cur, bad_cur = st.m1, st.bad
                        if (m1_cur >= M1_TARGET and
                                100.0 * bad_cur / st.n <= M2_TARGET):
                            target = True
                            break
                if target:
                    break
        if accepted == 0:
            break
    final = State(st.b, L, W, H)
    ok = full_validate(final)
    c3 = c3_violations([(p[BTI], p[BX], p[BY], p[BZ], p[BW], p[BD], p[BH])
                        for p in final.b])
    return {
        "n": final.n,
        "feas_col": census["feas_col"], "impr_col": census["impr_col"],
        "feas_swap": census["feas_swap"], "impr_swap": census["impr_swap"],
        "greedy_moves": moves, "passes": passes,
        "m1_f": final.m1, "bad_f": final.bad,
        "m2_f": 100.0 * final.bad / final.n,
        "target": target, "validate_ok": ok and c3 == 0, "c3": c3,
    }


def full_validate(st):
    """Independent O(n^2) mirror of plp_stack::final_validate."""
    n = st.n
    for (x, y, z, w, d, h, _) in st.b:
        if x < 0 or y < 0 or z < 0 or x + w > st.L or y + d > st.W or z + h > st.H:
            return False
    for a in range(n):
        xa, ya, za, wa, da, ha, _ = st.b[a]
        for b in range(a + 1, n):
            xb, yb, zb, wb, db, hb, _ = st.b[b]
            if (ov(xa, xa + wa, xb, xb + wb) > 0 and
                    ov(ya, ya + da, yb, yb + db) > 0 and
                    ov(za, za + ha, zb, zb + hb) > 0):
                return False
        if za > 0:
            area = 0
            for (ox, oy, oz, ow, od, oh, _) in st.b:
                if oz + oh != za:
                    continue
                s = ov(xa, xa + wa, ox, ox + ow) * ov(ya, ya + da, oy, oy + od)
                if s:
                    area += s
            if area != wa * da:
                return False
    return True


def run_case(args):
    inst, arm, out_dir = args
    name = "BR1_%03d" % inst
    ipath = os.path.join(INST_DIR, name + ".txt")
    jpath = os.path.join(BASE, "results_guide", "GO5_pilot_%s" % arm, name + ".json")
    if not (os.path.exists(ipath) and os.path.exists(jpath)):
        return {"instance": name, "arm": arm, "error": "missing input"}
    L, W, H = load_instance(ipath)
    boxes, d = load_boxes(jpath)
    src_m1, src_m2 = d.get("m1"), d.get("m2")
    try:
        r = measure_and_greedy(boxes, L, W, H)
    except Exception as e:  # noqa: BLE001 - measurement tool, record failure
        return {"instance": name, "arm": arm, "error": repr(e)}
    r.update({"instance": name, "arm": arm,
              "m1_0": src_m1, "m2_0": src_m2,
              "vol": d.get("volume_cm3")})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A2,A5,A6")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="logs/proto_go6_amend.jsonl")
    ap.add_argument("--single", nargs=2, metavar=("INST", "ARM"), default=None)
    a = ap.parse_args()
    cases = []
    if a.single:
        cases.append((int(a.single[0]), a.single[1], None))
    else:
        for arm in a.arms.split(","):
            for i in range(1, a.count + 1):
                cases.append((i, arm, None))
    with Pool(a.workers) as pool:
        results = pool.map(run_case, cases)
    outp = os.path.join(BASE, a.out)
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    hdr = ("%-9s %-3s %5s %7s %6s | %4s %4s %4s %4s | %5s %7s %6s %6s %s" %
           ("inst", "arm", "n", "m1_0", "m2_0", "fc", "ic", "fs", "is",
            "mv", "m1_f", "m2_f", "tgt", "val"))
    print(hdr)
    for r in results:
        if "error" in r:
            print("%-9s %-3s ERROR %s" % (r["instance"], r["arm"], r["error"]))
            continue
        print("%-9s %-3s %5d %7.3f %6.2f | %4d %4d %4d %4d | %5d %7.3f %6.2f %6s %s" % (
            r["instance"], r["arm"], r["n"], r["m1_0"], r["m2_0"],
            r["feas_col"], r["impr_col"], r["feas_swap"], r["impr_swap"],
            r["greedy_moves"], r["m1_f"], r["m2_f"],
            "YES" if r["target"] else "no",
            "ok" if r["validate_ok"] else "BAD"))
    ok = [r for r in results if "error" not in r]
    if ok:
        nt = sum(1 for r in ok if r["target"])
        ni = sum(1 for r in ok if r["impr_col"] or r["impr_swap"])
        nb = sum(1 for r in ok if not r["validate_ok"])
        print("cases=%d any_improving=%d target_reached=%d validate_bad=%d" %
              (len(ok), ni, nt, nb))


if __name__ == "__main__":
    main()
