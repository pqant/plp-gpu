#!/usr/bin/env python3
"""GO7 pre-C++ prototype (research measurement tool; NOT the locked repair
binary). Measures whether the frozen SLAB re-carving neighborhood of
GO7_BRIEF.md finds strictly m1-improving accepted slabs on the 30 frozen
GO5_pilot champions (BR1_001..010 x {A2,A5,A6}) before any C++ is written.

SLAB MOVE (the non-local move class the GO6 finding demands -- rigid local
moves leave the supporter sum invariant under the 100%-support EQUALITY):
  window W = [x0,x1) x [y0,y1) from distinct box x/y edges (clipped to the
  container); floor z0 from a distinct box bottom plane (incl. 0);
  R = every box with bottom z >= z0 whose footprint intersects the interior
  of W; attempt only when 4 <= |R| <= 32.
  R is REMOVED, then every box of R is re-placed deterministically, each
  fully inside W in xy, by the frozen greedy:
    order: height desc, item_type asc, (z,y,x) asc of the removed state;
    planes: {z0} u {top of an un-moved box intersecting W (>= z0)} u {top
    of an already re-placed box}; x/y corners from those supporters' edges
    (clipped into W) plus the window corners; deduped, (z,x,y)-ascending,
    capped 96 per box;
    feasibility per placement: in-window xy + z bounds, no volume overlap
    with un-moved or re-placed boxes, support-area EQUALITY from un-moved
    supporter tops + re-placed tops below (a placement that would leave a
    box above double-supported is rejected);
    score: (supporter-count desc, lateral-contacts desc, (z,x,y) asc);
    any box without a feasible placement => attempt FAILS, rolls back
    (no partial re-stack is ever emitted).
  Enumeration frozen: z0 asc, then (x0,x1,y0,y1) asc; attempt cap 1500.
  Acceptance frozen lexicographic (m1 up by > EPS, else m2_bad down) +
  c3 stays 0 on the accepted state; best slab of a pass (m1 max, bad min,
  then enumeration order); stop at target / no accept / 8 passes / tlimit.

State, metrics (m1_std / m2_pct mirrors), load helpers, full_validate and
is_improving are imported from proto_go6_amend.py (the GO6-validated
independent mirror); C3 via the frozen select_go5.c3_violations (TAU = 0.5).

Usage:
    python proto_go7_slab.py [--arms A2,A5,A6] [--count 10] \
        [--out logs/proto_go7_slab.jsonl] [--workers 10] [--single INST ARM] \
        [--tlimit 300]
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from bisect import bisect_left
from multiprocessing import Pool

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from proto_go6_amend import (State, load_instance, load_boxes, ov,
                             full_validate, is_improving,
                             BX, BY, BZ, BW, BD, BH, BTI, EPS, CELL)
from select_go5 import c3_violations

INST_DIR = os.path.join(BASE, "..", "data", "instances_full")
M1_TARGET = 2.02
M2_TARGET = 8.50
CAND_CAP = 96          # frozen cap per box per attempt (GO7_BRIEF)
MAX_PASSES = 8
ATTEMPT_CAP = 1500     # per champion
R_MIN, R_MAX = 4, 32


def support_ok(st, j, x, y, z, w, d, removed, placed):
    return st.support_area(j, x, y, z, w, d, removed, placed) == w * d


def overlap_any(st, x, y, z, w, d, h, removed, placed, placed_ids):
    """Volume overlap vs un-moved world (grid) or already re-placed boxes."""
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
                    return True
    for (pj, px, py, pz, pw, pd, ph) in placed:
        if (ov(x, x + w, px, px + pw) > 0 and
                ov(y, y + d, py, py + pd) > 0 and
                ov(z, z + h, pz, pz + ph) > 0):
            return True
    return False


def try_slab(st, z0, x0, x1, y0, y1, Rids):
    """Run one frozen slab re-stack attempt with region Rids pre-counted by
    the scan. None => attempt fails (rollback) or region invalid."""
    L, W, H = st.L, st.W, st.H
    R = list(Rids)
    removed = set(R)
    if not (R_MIN <= len(removed) <= R_MAX):
        return None
    ww, wd = x1 - x0, y1 - y0
    for j in removed:
        if st.b[j][BW] > ww or st.b[j][BD] > wd:
            return None
    # non-removed boxes resting (partially) on R: their support must be
    # restored by the re-stack (equality re-check after the re-stack)
    at_risk = set()
    for j in R:
        x, y, z, w, d, h, _ = st.b[j]
        for k in st.by_bot.get(z + h, ()):
            if k in removed:
                continue
            ox, oy, oz, ow, od, oh, _ = st.b[k]
            if ov(x, x + w, ox, ox + ow) > 0 and ov(y, y + d, oy, oy + od) > 0:
                at_risk.add(k)
    order = sorted(R, key=lambda j: (-st.b[j][BH], st.b[j][BTI],
                                     st.b[j][BZ], st.b[j][BY], st.b[j][BX]))
    world_w = [k for k in range(st.n) if k not in removed and
               ov(st.b[k][BX], st.b[k][BX] + st.b[k][BW], x0, x1) > 0 and
               ov(st.b[k][BY], st.b[k][BY] + st.b[k][BD], y0, y1) > 0]

    def clip(v, span, lo, hi):
        return max(lo, min(v, hi - span))

    placed = []            # (id,x,y,z,w,d,h)
    placed_ids = set()
    placed_tops = defaultdict(list)  # top plane -> supporter tuples
    for j in order:
        _, _, _, w, d, h, _ = st.b[j]
        planes = set()
        if z0 + h <= H:
            planes.add(z0)
        for pz in list(placed_tops):
            if pz >= z0 and pz + h <= H:
                planes.add(pz)
        for k in world_w:
            top = st.b[k][BZ] + st.b[k][BH]
            if top >= z0 and top + h <= H:
                planes.add(top)
        # candidates: (z,x,y)-ascending frozen stream, deduped, capped
        cands = []
        seen = set()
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
                        break
                if len(cands) >= CAND_CAP:
                    break
            if len(cands) >= CAND_CAP:
                break
        best = None  # (sup, contacts, (z,x,y)); first stream wins score ties
        for (pz, cx, cy) in cands:
            if cx < x0 or cx + w > x1 or cy < y0 or cy + d > y1:
                continue
            if pz < z0 or pz + h > H:
                continue
            if overlap_any(st, cx, cy, pz, w, d, h, removed, placed, placed_ids):
                continue
            # no already-placed box may end up double-supported from below
            bad_stack = False
            for (pj, px, py, ppz, pw, pd_, ph) in placed:
                if ppz == pz + h and (ov(cx, cx + w, px, px + pw) > 0 and
                                      ov(cy, cy + d, py, py + pd_) > 0):
                    bad_stack = True
                    break
            if bad_stack:
                continue
            if not support_ok(st, j, cx, cy, pz, w, d, removed, placed):
                continue
            sup = st.sup_count(j, cx, cy, pz, w, d, removed, placed)
            con = st.contacts_at(j, cx, cy, pz, w, d, h, removed, placed)
            if best is None or sup > best[0] or (sup == best[0] and con > best[1]):
                best = (sup, con, (pz, cx, cy))
        if best is None:
            return None  # attempt fails -> rollback (no partial emission)
        _, _, (pz, cx, cy) = best
        pl = (j, cx, cy, pz, w, d, h)
        placed.append(pl)
        placed_ids.add(j)
        placed_tops[pz + h].append(pl)

    # ---- global equality re-check (catches every support-side regression) -
    for (j, x, y, z, w, d, h) in placed:
        if not support_ok(st, j, x, y, z, w, d, removed, placed):
            return None
    for k in at_risk:
        o = st.b[k]
        if not support_ok(st, k, o[BX], o[BY], o[BZ], o[BW], o[BD],
                          removed, placed):
            return None
    for (j, x, y, z, w, d, h) in placed:
        for k in st.by_bot.get(z + h, ()):
            if k in removed:
                continue
            o = st.b[k]
            if (ov(x, x + w, o[BX], o[BX] + o[BW]) > 0 and
                    ov(y, y + d, o[BY], o[BY] + o[BD]) > 0):
                if not support_ok(st, k, o[BX], o[BY], o[BZ], o[BW], o[BD],
                                  removed, placed):
                    return None
    newb = list(st.b)
    for (j, x, y, z, w, d, h) in placed:
        newb[j] = (x, y, z, w, d, h, st.b[j][BTI])
    return newb


def measure_and_greedy(boxes, L, Wc, H, tlimit=300.0):
    """Frozen slab enumeration + lexicographic best-improvement pass loop."""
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
        best = None  # (m1, bad, boxes, order_idx)
        # ---- frozen window enumeration: z0 asc, x0,x1,y0,y1 asc ----------
        xs = sorted({min(max(v, 0), L) for b in boxes
                     for v in (b[BX], b[BX] + b[BW])})
        ys = sorted({min(max(v, 0), Wc) for b in boxes
                     for v in (b[BY], b[BY] + b[BD])})
        zps = sorted({0} | {b[BZ] for b in boxes})
        done = False
        for z0 in zps:
            above = [j for j in range(st.n) if st.b[j][BZ] >= z0]
            if len(above) < R_MIN:
                continue
            above_x = sorted(above, key=lambda j: st.b[j][BX])
            for x0 in xs:
                if x0 >= L:
                    continue
                p = 0
                qual = []
                for x1 in xs:
                    if x1 <= x0:
                        continue
                    while p < len(above_x) and st.b[above_x[p]][BX] < x1:
                        q = above_x[p]
                        if st.b[q][BX] + st.b[q][BW] > x0:
                            qual.append(q)
                        p += 1
                    if len(qual) < R_MIN:
                        continue
                    qual_y = sorted(qual, key=lambda j: st.b[j][BY])
                    for y0 in ys:
                        if y0 >= Wc:
                            continue
                        act0 = [q for q in qual_y
                                if st.b[q][BY] + st.b[q][BD] > y0]
                        if len(act0) < R_MIN:
                            continue
                        ys0 = [st.b[q][BY] for q in act0]
                        for y1 in ys:
                            if y1 <= y0:
                                continue
                            cnt = bisect_left(ys0, y1)
                            if R_MIN <= cnt <= R_MAX:
                                Rids = [act0[t] for t in range(cnt)]
                                census["attempts"] += 1
                                newb = try_slab(st, z0, x0, x1, y0, y1, Rids)
                                if newb is not None:
                                    census["complete"] += 1
                                    ns = State(newb, L, Wc, H)
                                    if is_improving(ns.m1, ns.bad,
                                                    m1_cur, bad_cur):
                                        c3 = c3_violations(
                                            [(p[BTI], p[BX], p[BY], p[BZ],
                                              p[BW], p[BD], p[BH])
                                             for p in ns.b])
                                        if c3 != 0:
                                            census["c3dirty"] += 1
                                        else:
                                            census["impr"] += 1
                                            if best is None or \
                                                    ns.m1 > best[0] + EPS or (
                                                    abs(ns.m1 - best[0]) <= EPS
                                                    and ns.bad < best[1]):
                                                best = (ns.m1, ns.bad,
                                                        newb, census["attempts"])
                                if (census["attempts"] >= ATTEMPT_CAP or
                                        time.time() > deadline):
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
            ns = State(cur, L, Wc, H)
            if ns.m1 >= M1_TARGET and 100.0 * ns.bad / ns.n <= M2_TARGET:
                target = True
        else:
            break  # pass with no accepted slab

    final = State(cur, L, Wc, H)
    ok = full_validate(final)
    c3 = c3_violations([(p[BTI], p[BX], p[BY], p[BZ], p[BW], p[BD], p[BH])
                        for p in final.b])
    return {
        "n": final.n,
        "attempts": census["attempts"], "complete": census["complete"],
        "impr": census["impr"], "c3dirty": census["c3dirty"],
        "greedy_slabs": accepted, "passes": passes,
        "m1_f": final.m1, "bad_f": final.bad,
        "m2_f": 100.0 * final.bad / final.n,
        "target": target, "validate_ok": ok and c3 == 0, "c3": c3,
        "t_s": round(time.time() - t0, 1),
    }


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
    src_m1, src_m2 = d.get("m1"), d.get("m2")
    try:
        r = measure_and_greedy(boxes, L, W, H, tlimit=tlimit)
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
    ap.add_argument("--out", default="logs/proto_go7_slab.jsonl")
    ap.add_argument("--single", nargs=2, metavar=("INST", "ARM"), default=None)
    ap.add_argument("--tlimit", type=float, default=300.0)
    a = ap.parse_args()
    cases = []
    if a.single:
        cases.append((int(a.single[0]), a.single[1], a.tlimit))
    else:
        for arm in a.arms.split(","):
            for i in range(1, a.count + 1):
                cases.append((i, arm, a.tlimit))
    with Pool(a.workers) as pool:
        results = pool.map(run_case, cases)
    outp = os.path.join(BASE, a.out)
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    hdr = ("%-9s %-3s %5s %7s %6s | %6s %5s %4s %4s | %5s %6s %7s %6s %5s %5s %5s" %
           ("inst", "arm", "n", "m1_0", "m2_0", "att", "cmp", "imp", "c3d",
            "slab", "pass", "m1_f", "m2_f", "tgt", "val", "t"))
    print(hdr)
    for r in results:
        if "error" in r:
            print("%-9s %-3s ERROR %s" % (r["instance"], r["arm"], r["error"]))
            continue
        print("%-9s %-3s %5d %7.3f %6.2f | %6d %5d %4d %4d | %5d %6d %7.3f %6.2f %5s %5s %5.1f" % (
            r["instance"], r["arm"], r["n"], r["m1_0"], r["m2_0"],
            r["attempts"], r["complete"], r["impr"], r["c3dirty"],
            r["greedy_slabs"], r["passes"], r["m1_f"], r["m2_f"],
            "YES" if r["target"] else "no",
            "ok" if r["validate_ok"] else "BAD", r["t_s"]))
    ok = [r for r in results if "error" not in r]
    if ok:
        nt = sum(1 for r in ok if r["target"])
        ni = sum(1 for r in ok if r["impr"])
        nb = sum(1 for r in ok if not r["validate_ok"])
        print("cases=%d any_improving=%d target_reached=%d validate_bad=%d" %
              (len(ok), ni, nt, nb))


if __name__ == "__main__":
    main()
