#!/usr/bin/env python3
"""GO11 pre-C++ prototype: closed-region exact re-stack (no greedy).

Registered kill criterion (GO11 lineage, designed from GO7's measured death):
zero strictly-improving accepted re-stacks over the SAME 30 frozen
GO5_pilot champions used by proto_go7_slab.py (arms A2,A5,A6 x BR1_001..010)
=> program GO11 INFEASIBLE, plp C++ is NEVER written.

Fixes measured in from GO7 (cp-181):
  1) rollback starvation: windows cut straddling boxes that could not be
     re-placed (~0.3% completion). FIX: CLOSED windows -- the removed set R
     contains ONLY boxes fully inside the xy window and above z0; edge boxes
     stay fixed.
  2) greedy re-stack re-produced the unchanged support-floor partition. FIX:
     exact DFS with full backtracking over (plane, x, y) candidates with an
     MRV dynamic box order (still deterministic: frozen tie order
     (-BH, BTI, z, y, x); candidate stream (z, x, y)-ascending, cap 96).
Support is required AT PLACEMENT (from unmoved world + already-placed boxes;
valid bottom-up assignments live in some branch under backtracking); a
no-double-support-of-above rule matches the engine predicate. Completion
re-checks: support equality for every re-placed box, every at-risk supporter,
every untouched box standing on the region; then full_validate + C3 (frozen
select_go5.c3_violations, TAU=0.5) + strict lexicographic (m1, -m2) gain.

Measurement only; registers nothing; public artifact (English).
"""
import os
import sys
import time
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from proto_go6_amend import (State, load_instance, load_boxes, ov,
                             full_validate, is_improving,
                             BX, BY, BZ, BW, BD, BH, BTI, EPS, CELL)
from select_go5 import c3_violations

INST_DIR = os.path.join(BASE, "..", "data", "instances_full")
M1_TARGET = 2.02
M2_TARGET = 8.50
CAND_CAP = 96
MAX_PASSES = 8
ATTEMPT_CAP = 1500
NODE_CAP = 20000
R_MIN, R_MAX = 4, 32


def clip(v, span, lo, hi):
    return max(lo, min(v, hi - span))


def feasible(st, j, x, y, z, w, d, h, removed, placed, placed_ids):
    """Engine-predicate checks at placement time."""
    if x < 0 or y < 0 or z < 0 or x + w > st.L or y + d > st.W or z + h > st.H:
        return False
    if x < st._wx0 or x + w > st._wx1 or y < st._wy0 or y + d > st._wy1:
        return False  # CLOSED window: re-placed boxes never leave the region
    b = st.b
    seen = set()
    for cx in range(x // CELL, (x + w - 1) // CELL + 1):
        for cy in range(y // CELL, (y + d - 1) // CELL + 1):
            for k in st.grid.get((cx, cy), ()):
                if k in removed or k in placed_ids or k in seen:
                    continue
                seen.add(k)
                ox, oy, oz, ow, od, oh, _ = b[k]
                if (ov(x, x + w, ox, ox + ow) > 0 and
                        ov(y, y + d, oy, oy + od) > 0 and
                        ov(z, z + h, oz, oz + oh) > 0):
                    return False
    for (pj, px, py, pz, pw, pd_, ph) in placed:
        if (ov(x, x + w, px, px + pw) > 0 and
                ov(y, y + d, py, py + pd_) > 0 and
                ov(z, z + h, pz, pz + ph) > 0):
            return False
        if pz == z + h and (ov(x, x + w, px, px + pw) > 0 and
                            ov(y, y + d, py, py + pd_) > 0):
            return False  # no double support of an already-placed box
    if not st.support_area(j, x, y, z, w, d, removed, placed) == w * d:
        return False
    return True


def gen_cands(st, j, removed, placed, placed_tops, z0, x0, x1, y0, y1):
    """(z,x,y)-ascending frozen candidate stream, cap CAND_CAP (GO7 stream,
    recomputed dynamically over current placements)."""
    _, _, _, w, d, h, _ = st.b[j]
    planes = set()
    if z0 + h <= st.H:
        planes.add(z0)
    for pz in list(placed_tops):
        if pz >= z0 and pz + h <= st.H:
            planes.add(pz)
    for k in st._world_w:
        top = st.b[k][BZ] + st.b[k][BH]
        if top >= z0 and top + h <= st.H:
            planes.add(top)
    cands, seen = [], set()
    for pz in sorted(planes):
        sups = [k for k in st.by_top.get(pz, ()) if k not in removed]
        sups += list(placed_tops.get(pz, ()))
        xs = {clip(x0, w, x0, x1), clip(x1, w, x0, x1)}
        ys = {clip(y0, d, y0, y1), clip(y1, d, y0, y1)}
        for pl in sups:
            if isinstance(pl, tuple):
                _, sxp, syp, szp, sw, sd, sh = pl
            else:
                q = st.b[pl]
                sxp, syp, sw, sd = q[BX], q[BY], q[BW], q[BD]
            xs.add(clip(sxp, w, x0, x1))
            xs.add(clip(sxp + sw, w, x0, x1))
            ys.add(clip(syp, d, y0, y1))
            ys.add(clip(syp + sd, d, y0, y1))
        for cx in sorted(xs):
            for cy in sorted(ys):
                key = (pz, cx, cy)
                if key in seen:
                    continue
                seen.add(key)
                cands.append(key)
                if len(cands) >= CAND_CAP:
                    return cands
    return cands


def try_restack_exact(st, z0, x0, x1, y0, y1, Rids):
    """One closed-window exact re-stack. None => fail (rollback)."""
    R = list(Rids)
    removed = set(R)
    if not (R_MIN <= len(removed) <= R_MAX):
        return None
    st._wx0, st._wx1, st._wy0, st._wy1 = x0, x1, y0, y1
    st._world_w = [k for k in range(st.n) if k not in removed and
                   ov(st.b[k][BX], st.b[k][BX] + st.b[k][BW], x0, x1) > 0 and
                   ov(st.b[k][BY], st.b[k][BY] + st.b[k][BD], y0, y1) > 0]
    at_risk = set()
    for j in R:
        x, y, z, w, d, h, _ = st.b[j]
        for k in st.by_bot.get(z + h, ()):
            if k in removed:
                continue
            o = st.b[k]
            if (ov(x, x + w, o[BX], o[BX] + o[BW]) > 0 and
                    ov(y, y + d, o[BY], o[BY] + o[BD]) > 0):
                at_risk.add(k)

    order = sorted(R, key=lambda j: (-st.b[j][BH], st.b[j][BTI],
                                     st.b[j][BZ], st.b[j][BY], st.b[j][BX]))
    placed = []            # (id,x,y,z,w,d,h)
    placed_ids = set()
    placed_tops = defaultdict(list)
    nodes = [0]

    def dfs(remaining):
        if not remaining:
            return True
        nodes[0] += 1
        if nodes[0] > NODE_CAP:
            raise TimeoutError
        # MRV dynamic pick (deterministic): fewest feasible candidates first
        best_j, best_cands = None, None
        for j in remaining:
            w, d, h = st.b[j][BW], st.b[j][BD], st.b[j][BH]
            cands = gen_cands(st, j, removed, placed, placed_tops,
                              z0, x0, x1, y0, y1)
            feas = [c for c in cands
                    if feasible(st, j, c[1], c[2], c[0], w, d, h,
                                removed, placed, placed_ids)]
            if not feas:
                return False
            if best_cands is None or len(feas) < len(best_cands):
                best_j, best_cands = j, feas
                if len(feas) == 1:
                    break
        j = best_j
        _, _, _, w, d, h, _ = st.b[j]
        remaining2 = [k for k in remaining if k != j]
        for (pz, cx, cy) in best_cands:
            pl = (j, cx, cy, pz, w, d, h)
            placed.append(pl)
            placed_ids.add(j)
            placed_tops[pz + h].append(pl)
            if dfs(remaining2):
                return True
            placed.pop()
            placed_ids.discard(j)
            placed_tops[pz + h].remove(pl)
        return False

    try:
        ok = dfs(order)
    except TimeoutError:
        return None
    if not ok:
        return None

    # ---- completion re-checks (GO7 mirror) --------------------------------
    for (j, x, y, z, w, d, h) in placed:
        if not st.support_area(j, x, y, z, w, d, removed, placed) == w * d:
            return None
    for k in at_risk:
        o = st.b[k]
        if not st.support_area(k, o[BX], o[BY], o[BZ], o[BW], o[BD],
                               removed, placed) == o[BW] * o[BD]:
            return None
    for (j, x, y, z, w, d, h) in placed:
        for k in st.by_bot.get(z + h, ()):
            if k in removed:
                continue
            o = st.b[k]
            if (ov(x, x + w, o[BX], o[BX] + o[BW]) > 0 and
                    ov(y, y + d, o[BY], o[BY] + o[BD]) > 0):
                if not st.support_area(k, o[BX], o[BY], o[BZ], o[BW], o[BD],
                                       removed, placed) == o[BW] * o[BD]:
                    return None
    newb = list(st.b)
    for (j, x, y, z, w, d, h) in placed:
        newb[j] = (x, y, z, w, d, h, st.b[j][BTI])
    return newb


def measure_closed(boxes, L, Wc, H, tlimit=300.0):
    t0 = time.time()
    st = State(boxes, L, Wc, H)
    cur = list(st.b)
    census = {"attempts": 0, "complete": 0, "impr": 0, "c3dirty": 0}
    accepted = 0
    passes = 0
    deadline = t0 + tlimit
    target = (st.m1 >= M1_TARGET and 100.0 * st.bad / st.n <= M2_TARGET)
    for _ in range(MAX_PASSES):
        if target or census["attempts"] >= ATTEMPT_CAP or time.time() > deadline:
            break
        passes += 1
        st = State(cur, L, Wc, H)
        m1_cur, bad_cur = st.m1, st.bad
        best = None
        xs = sorted({min(max(v, 0), L) for b in boxes
                     for v in (b[BX], b[BX] + b[BW])})
        ys = sorted({min(max(v, 0), Wc) for b in boxes
                     for v in (b[BY], b[BY] + b[BD])})
        zps = sorted({0} | {b[BZ] for b in boxes})
        done = False
        scanned = 0
        for z0 in zps:
            above = [j for j in range(st.n) if st.b[j][BZ] >= z0]
            if len(above) < R_MIN:
                continue
            for x0 in xs:
                if x0 >= L:
                    continue
                for x1 in xs:
                    if x1 <= x0:
                        continue
                    for y0 in ys:
                        if y0 >= Wc:
                            continue
                        for y1 in ys:
                            if y1 <= y0:
                                continue
                            scanned += 1
                            if scanned > 60000 or time.time() > deadline:
                                done = True
                                break
                            # CLOSED window: only fully-inside boxes removed
                            R = [j for j in above
                                 if st.b[j][BX] >= x0 and
                                 st.b[j][BX] + st.b[j][BW] <= x1 and
                                 st.b[j][BY] >= y0 and
                                 st.b[j][BY] + st.b[j][BD] <= y1]
                            if not (R_MIN <= len(R) <= R_MAX):
                                continue
                            census["attempts"] += 1
                            nb = try_restack_exact(st, z0, x0, x1, y0, y1, R)
                            if nb is None:
                                continue
                            census["complete"] += 1
                            ns = State(nb, L, Wc, H)
                            c3 = c3_violations(
                                [(p[BTI], p[BX], p[BY], p[BZ], p[BW],
                                  p[BD], p[BH]) for p in nb])
                            if c3 != 0:
                                census["c3dirty"] += 1
                                continue
                            if is_improving(ns.m1, ns.bad, m1_cur, bad_cur):
                                if (best is None or ns.m1 > best[0] + EPS or
                                        (abs(ns.m1 - best[0]) <= EPS and
                                         ns.bad < best[1])):
                                    best = (ns.m1, ns.bad, nb)
                            if census["attempts"] >= ATTEMPT_CAP or \
                                    time.time() > deadline:
                                done = True
                                break
                        if done:
                            break
                    if done:
                        break
                if done:
                    break
            if done:
                break
        if best is not None:
            cur = best[2]
            accepted += 1
            census["impr"] += 1
        elif census["attempts"] >= ATTEMPT_CAP or time.time() > deadline:
            break
    final = State(cur, L, Wc, H)
    ok = full_validate(final)
    c3 = c3_violations([(p[BTI], p[BX], p[BY], p[BZ], p[BW], p[BD], p[BH])
                        for p in final.b])
    return {"attempts": census["attempts"], "complete": census["complete"],
            "impr": census["impr"], "c3dirty": census["c3dirty"],
            "greedy_slabs": accepted, "passes": passes,
            "m1_f": final.m1, "bad_f": final.bad,
            "m2_f": 100.0 * final.bad / final.n,
            "target": target, "validate_ok": ok and c3 == 0, "c3": c3,
            "t_s": round(time.time() - t0, 1)}


def run_case(args):
    inst, arm, tlimit = args
    name = "BR1_%03d" % inst
    ipath = os.path.join(INST_DIR, name + ".txt")
    jpath = os.path.join(BASE, "results_guide", "GO5_pilot_%s" % arm,
                         name + ".json")
    if not (os.path.exists(ipath) and os.path.exists(jpath)):
        return {"instance": name, "arm": arm, "error": "missing input"}
    L, W, H = load_instance(ipath)
    boxes, d = load_boxes(jpath)
    try:
        r = measure_closed(boxes, L, W, H, tlimit=tlimit)
    except Exception as e:  # noqa: BLE001 - measurement tool
        return {"instance": name, "arm": arm, "error": repr(e)}
    r.update({"instance": name, "arm": arm,
              "m1_0": d.get("m1"), "m2_0": d.get("m2")})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A2,A5,A6")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="logs/proto_go11_closed.jsonl")
    ap.add_argument("--single", nargs=2, metavar=("INST", "ARM"), default=None)
    ap.add_argument("--tlimit", type=float, default=300.0)
    a = ap.parse_args()
    cases = []
    if a.single:
        cases = [(int(a.single[0]), a.single[1], a.tlimit)]
    else:
        for arm in a.arms.split(","):
            for i in range(1, a.count + 1):
                cases.append((i, arm, a.tlimit))
    os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)
    t0 = time.time()
    with open(a.out, "w") as f:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(run_case, cases):
                f.write(json.dumps(r) + "\n")
                f.flush()
    print("done %d cases in %.1fs -> %s" % (len(cases), time.time() - t0, a.out))


if __name__ == "__main__":
    main()
