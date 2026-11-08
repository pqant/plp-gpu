"""GO12 pre-C++ probe: residual-void exact fill upper bound (CP-SAT).

Registers nothing; measurement only (no-idle architecture). Given a frozen
champion placement (locked engine output), we ask: what is the MAXIMUM extra
volume achievable by packing the residual (unplaced) box multiset into the
container AROUND the champion boxes? Support/gravity constraints are
deliberately OMITTED so the result is an UPPER BOUND: if even this bound
cannot reach the needed fill, the support-constrained exact fill is
infeasible by construction (registered kill-criterion direction for GO12).

3D no-overlap is enforced per pair via a 6-literal separation clause (two
boxes must be disjoint on at least one axis); presence literals make the
clause inactive when either residual box is unused.

Usage: go12_cpsat.py <champion_json> --inst <instance.txt> [--seconds 60]
Prints one JSON line: n_placed, n_residual, status, extra_vol, champ_fill,
ub_fill.
"""
import json
import sys
from ortools.sat.python import cp_model


def parse_instance(path):
    lines = [l.strip() for l in open(path) if l.strip()]
    L, W, H = (int(v) for v in lines[2].split())
    types = []  # (id, (w,h,l), flags(wf,hf,lf), count)
    for line in lines[4:]:
        p = [int(v) for v in line.split()]
        types.append((p[0], (p[1], p[3], p[5]), (p[2], p[4], p[6]), p[7]))
    return L, W, H, types


def allowed_dims(dims, flags):
    w, h, l = dims
    wf, hf, lf = flags
    out = set()
    if lf:
        out.add((w, h, l))
        out.add((h, w, l))
    if wf:
        out.add((l, h, w))
        out.add((h, l, w))
    if hf:
        out.add((l, w, h))
        out.add((w, l, h))
    return sorted(out)


def main():
    jpath = sys.argv[1]
    seconds = 60
    if "--seconds" in sys.argv:
        seconds = int(sys.argv[sys.argv.index("--seconds") + 1])
    inst = sys.argv[sys.argv.index("--inst") + 1]

    d = json.load(open(jpath))
    placed = d["placements"]
    L, W, H, types = parse_instance(inst)
    V = L * W * H

    used = {}
    for p in placed:
        used[p[0] + 1] = used.get(p[0] + 1, 0) + 1
    residual = []  # (tid, [orientation dims])
    for tid, dims, flags, cnt in types:
        spare = cnt - used.get(tid, 0)
        if spare < 0:
            print(json.dumps({"error": "placed>total on type %d" % tid}))
            return
        opts = allowed_dims(dims, flags)
        residual.extend([(tid, opts)] * spare)

    m = cp_model.CpModel()
    boxes = []  # (ix, iy, iz, pres or None)
    for p in placed:
        _, x, y, z, dx, dy, dz = p
        k = len(boxes)
        boxes.append((
            m.NewIntervalVar(x, dx, x + dx, "fx%d" % k),
            m.NewIntervalVar(y, dy, y + dy, "fy%d" % k),
            m.NewIntervalVar(z, dz, z + dz, "fz%d" % k), None))
    vols = []
    opt_refs = []  # (tid, dx, dy, dz, lit, x, y, z) per orientation option
    for i, (tid, opts) in enumerate(residual):
        use = m.NewBoolVar("u%d" % i)
        chosen = None
        for j, (dx, dy, dz) in enumerate(opts):
            lit = m.NewBoolVar("o%d_%d" % (i, j))
            m.Add(lit <= use)
            x = m.NewIntVar(0, L - dx, "x%d_%d" % (i, j))
            y = m.NewIntVar(0, W - dy, "y%d_%d" % (i, j))
            z = m.NewIntVar(0, H - dz, "z%d_%d" % (i, j))
            opt_refs.append((tid - 1, dx, dy, dz, lit, x, y, z))
            k = len(boxes)
            boxes.append((
                m.NewOptionalIntervalVar(x, dx, x + dx, lit, "ix%d_%d" % (i, j)),
                m.NewOptionalIntervalVar(y, dy, y + dy, lit, "iy%d_%d" % (i, j)),
                m.NewOptionalIntervalVar(z, dz, z + dz, lit, "iz%d_%d" % (i, j)),
                use))
            m.Add(x + dx <= L).OnlyEnforceIf(lit)
            m.Add(y + dy <= W).OnlyEnforceIf(lit)
            m.Add(z + dz <= H).OnlyEnforceIf(lit)
            if chosen is None:
                chosen = [lit]
            else:
                chosen.append(lit)
        if chosen:
            m.Add(sum(chosen) <= 1)
        vols.append(sum(dx * dy * dz * o for (dx, dy, dz), o in zip(opts, chosen)))

    # pairwise 6-way separation (inactive when either box is absent)
    n = len(boxes)
    for i in range(n):
        ix, iy, iz, pi = boxes[i]
        for j in range(i + 1, n):
            jx, jy, jz, pj = boxes[j]
            lits = []
            for a, b, rev in ((ix, jx, False), (jx, ix, False),
                              (iy, jy, False), (jy, iy, False),
                              (iz, jz, False), (jz, iz, False)):
                s = m.NewBoolVar("s%d_%d_%d" % (i, j, len(lits)))
                m.Add(b.StartExpr() >= a.EndExpr()).OnlyEnforceIf(s)
                lits.append(s)
            if pi is not None:
                lits.append(pi.Not())
            if pj is not None:
                lits.append(pj.Not())
            m.AddBoolOr(lits)

    m.Maximize(sum(vols))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 4
    st = solver.Solve(m)
    extra = solver.ObjectiveValue() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else 0
    champ_vol = sum(p[4] * p[5] * p[6] for p in placed)
    out = {
        "json": jpath,
        "n_placed": len(placed),
        "n_residual": len(residual),
        "status": solver.StatusName(st),
        "extra_vol": int(extra),
        "champ_fill": round(100.0 * champ_vol / V, 2),
        "ub_fill": round(100.0 * (champ_vol + extra) / V, 2),
    }
    # --dump: export chosen residual placements [type-1, x, y, z, dx, dy, dz]
    # so support can be re-checked offline (GO12 turn registered cp-183).
    if "--dump" in sys.argv and st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        added = []
        for (t, dx, dy, dz, lit, x, y, z) in opt_refs:
            if solver.Value(lit):
                added.append([t, int(solver.Value(x)), int(solver.Value(y)),
                              int(solver.Value(z)), dx, dy, dz])
        out["added"] = added
    print(json.dumps(out))


if __name__ == "__main__":
    main()
