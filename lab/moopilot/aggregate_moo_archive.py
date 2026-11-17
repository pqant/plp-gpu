#!/usr/bin/env python3
"""ARCHIVE 1 offline re-selection (Task 4-A, cp-212+, MOOPILOT_BRIEF follow-up).

Reads the --archive 500 dumps (results_archive/CLS/f1.3-a500/*.json). Each run
JSON carries the emitted champion plus "cands[]": every DISTINCT iteration
packing the mode-2 run saw, each already re-checked by the frozen engine
predicate before dump (c3_violations must be 0; recomputed here as a guard).

Selection model (registered before seeing results, per cp-212 handoff):
  eligible(c)  <=> C3 == 0 (recomputed over c.placements)
  pick_i(f)    = argmax volume over instance-i candidates with m1 >= f
  per-instance floors f_i are chosen greedily to maximize class-mean fill
  subject to class-mean M1 >= OFFLINE_M1 (1.20 buffer over the 1.14 WIN gate).
Equivalently: each instance contributes its Pareto frontier on (fill, m1);
we start every instance at its max-fill point and repeatedly buy M1 with the
cheapest fill-per-M1 exchange until the class mean clears 1.20.

Prints the approved 20-column (CLASS, Floor)-row table with four rows per
hard class:
  1.3        online SALVO/ARCHIVE-floor champion from results_moop (paired ref)
  1.3-a500   raw champion of the archive run itself (control, no offline pick)
  sel1.20    offline greedy re-selection (the WIN candidate row)
  maxvol     unconstrained max-volume oracle (upper bound if M1 were free)
Plus an audit TSV (logs/moop_archive_selection.tsv) with the chosen candidate
and implied floor per instance. Usage: python aggregate_moo_archive.py
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PLP, "blockproof"))
sys.path.insert(0, os.path.join(PLP, "fullcampaign"))
from m1_metric import read_container  # noqa: E402
from select_go4 import c3_violations  # noqa: E402

PB = json.load(open(os.path.join(PLP, "fullcampaign", "corpus_scan_2026-11-08",
                                 "pb_class_table.json")))
PEERS = ("HB_BGM2003", "GRASP_MO")
SQUARE = {"HBal": "🟦", "HBR": "🟨", "GAGB": "🟪", "HE": "🟧",
          "HB_BGM2003": "🟫", "GRASP_MO": "🟩"}
PEER_COLS = ("HBal", "HBR", "GAGB", "HE", "HB_BGM2003", "GRASP_MO")
FILL_PEERS = ("HBal", "HBR", "GAGB", "HE", "HB_BGM2003", "GRASP_MO")
M1_PEER_KEYS = ("HBal", "HBR", "HB_BGM2003", "GRASP_MO")
OFFLINE_M1 = 1.20          # buffer above the 1.14 WIN gate during selection
WIN_M1 = 1.14              # final gate for the WIN claim
CLASSES = ("BR4", "BR5", "BR6", "BR7")
CELL = os.environ.get("MOO_ARCHIVE_CELL", "f1.3-a500")
# MOO_ARCHIVE_CELLS (comma-separated) merges several seed cells into one
# candidate pool per instance (seed-union arms, e.g. lnst1s1..4). When unset,
# behaviour is byte-identical to the single-CELL mode.
CELLS = [c.strip() for c in
         os.environ.get("MOO_ARCHIVE_CELLS", "").split(",") if c.strip()] \
    or [CELL]
LABEL = os.environ.get("MOO_ARCHIVE_LABEL",
                       CELLS[0][1:] if len(CELLS) == 1
                       else "-".join(c.split("-")[-1] for c in CELLS) + "-union")
INST_DIR = os.path.join(PLP, "data", "instances_full")
MOOP_DIR = os.path.join(HERE, "results_moop")
ARCH_DIR = os.path.join(HERE, os.environ.get("MOO_ARCHIVE_TREE", "results_archive"))
AUDIT = os.path.join(HERE, "logs",
                     os.environ.get("MOO_ARCHIVE_AUDIT", "moop_archive_selection.tsv"))


def pval(d, peer, idx):
    v = (d or {}).get(peer)
    if not v or idx >= len(v):
        return None
    s = v[idx]
    if s in (None, "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def pstr(d, peer, idx):
    v = (d or {}).get(peer)
    if not v or idx >= len(v) or v[idx] in (None, "-"):
        return "-"
    return str(v[idx])


def rank(val, peer_vals):
    if val is None:
        return "-"
    return 1 + sum(1 for v in peer_vals if v is not None and v > val)


def load_online(cls, floor):
    """name -> (fill, m1, m2, c3) from results_moop rows (frozen reference)."""
    rows = {}
    for p in sorted(glob.glob(os.path.join(MOOP_DIR, cls, f"f{floor}", "*.json"))):
        if os.path.getsize(p) < 2:
            continue
        name = os.path.basename(p)[:-5]
        dims = read_container(name, [INST_DIR])
        if dims is None:
            print(f"!! missing instance file {name}", file=sys.stderr)
            continue
        try:
            dd = json.load(open(p))
        except json.JSONDecodeError:
            print(f"!! partial json (retry next pull): {name}", file=sys.stderr)
            continue
        r = (dd.get("rows") or [dd])[0]
        if "volume_cm3" not in r:
            continue
        rows[name] = (100.0 * r["volume_cm3"] / (dims[0] * dims[1] * dims[2]),
                      r.get("m1", 0.0), r.get("m2", 0.0),
                      c3_violations(dd["placements"]))
    return rows


def load_archives(cls):
    """name -> dict(raw=(fill,m1,m2,c3), cands=[(fill,m1,m2,c3), ...],
    distinct=int) from the --archive dumps. Candidates failing the recomputed
    frozen predicate are dropped here (engine already dropped invalid ones)."""
    out = {}
    for cell in CELLS:
        for p in sorted(glob.glob(os.path.join(ARCH_DIR, cls, cell, "*.json"))):
            if os.path.getsize(p) < 2:
                continue
            name = os.path.basename(p)[:-5]
            dims = read_container(name, [INST_DIR])
            if dims is None:
                print(f"!! missing instance file {name}", file=sys.stderr)
                continue
            L, W, H = dims
            try:
                dd = json.load(open(p))
            except json.JSONDecodeError:
                print(f"!! partial json (retry next pull): {name}", file=sys.stderr)
                continue
            r = (dd.get("rows") or [dd])[0]
            if "volume_cm3" not in r:
                continue
            scale = 100.0 / (L * W * H)
            raw = (scale * r["volume_cm3"], r.get("m1", 0.0), r.get("m2", 0.0),
                   c3_violations(dd["placements"]))
            cands = []
            for c in dd.get("cands", []):
                fill = scale * c["v"]
                if fill > 100.5:  # unit sanity: volume must be in cm3
                    print(f"!! candidate fill {fill:.1f} > 100 for {name} - "
                          f"unit mismatch, aborting", file=sys.stderr)
                    sys.exit(2)
                if c3_violations(c["placements"]) != 0:
                    continue
                cands.append((fill, c["m1"], c["m2"], 0))
            prev = out.get(name)
            if prev is None:
                out[name] = {"raw": raw, "cands": cands,
                             "distinct": dd.get("archive_distinct", len(cands))}
            else:  # seed-union merge: pool candidates, keep best raw champion
                prev["cands"].extend(cands)
                if raw[0] > prev["raw"][0]:
                    prev["raw"] = raw
                prev["distinct"] += dd.get("archive_distinct", len(cands))
    return out


def frontier(cands):
    """Pareto points on (fill desc, m1 strictly increasing) over (fill, m1, m2).
    Point k is exactly pick(f) for f = its m1: no other candidate has both
    m1 >= its m1 and fill > its fill. Index 0 is the max-fill point."""
    pts = sorted(set(cands), key=lambda t: (-t[0], -t[1], t[2]))
    front, best_m1 = [], None
    for fill, m1, m2 in pts:
        if best_m1 is None or m1 > best_m1 + 1e-12:
            front.append((fill, m1, m2))
            best_m1 = m1
    return front


def greedy_select(instances, target):
    """instances: list of frontiers. Start at max-fill; buy M1 at the cheapest
    fill-per-M1 exchange until the mean M1 clears target. Returns (choices,
    feasible)."""
    choice = [0] * len(instances)

    def mean_m1():
        return sum(fr[c][1] for fr, c in zip(instances, choice)) / len(instances)

    while mean_m1() < target:
        best = None  # (ratio, -gain, i)
        for i, fr in enumerate(instances):
            if choice[i] + 1 >= len(fr):
                continue
            gain = fr[choice[i] + 1][1] - fr[choice[i]][1]
            cost = fr[choice[i]][0] - fr[choice[i] + 1][0]
            if gain <= 1e-12:
                continue
            ratio = cost / gain
            cand = (ratio, -gain, i)
            if best is None or cand < best:
                best = cand
        if best is None:
            return choice, False
        choice[best[2]] += 1
    return choice, True


def stats(rows):
    n = len(rows)
    if n == 0:
        return None
    return (sum(v[0] for v in rows.values()) / n,
            sum(v[1] for v in rows.values()) / n,
            sum(v[2] for v in rows.values()) / n,
            sum(v[3] for v in rows.values()))


def main():
    audit = open(AUDIT, "w")
    audit.write("class\tinstance\tarm\tfill\tm1\tm2\tc3\timplied_floor\t"
                "cand_count\n")
    header = ("| CLASS | Floor | n | ⭐ fill | ⭐ M1 | M2 | C3 | 📊 fill | 📊 M1"
              " | vs BGM | vs GRASP | d_fill/BR27 | d_M1/BR27 | WIN"
              " | 🟦 HBal | 🟨 HBR | 🟪 GAGB | 🟧 HE | 🟫 BGM2003 | 🟩 GRASP_MO |")
    lines = [header, "|" + "---|" * 20]
    wins = []
    pending = []
    for cls in CLASSES:
        idx = int(cls[2:]) - 1
        best_f = max((v for v in (pval(PB["fill"], p, idx) for p in FILL_PEERS)
                      if v is not None), default=None)
        best_m = max((v for v in (pval(PB["M1"], p, idx) for p in M1_PEER_KEYS)
                      if v is not None), default=None)
        lead_f = next((p for p in FILL_PEERS
                       if pval(PB["fill"], p, idx) == best_f), None)
        lead_m = next((p for p in M1_PEER_KEYS
                       if pval(PB["M1"], p, idx) == best_m), None)
        bgm = pval(PB["fill"], "HB_BGM2003", idx) or 0.0
        grasp = pval(PB["fill"], "GRASP_MO", idx) or 0.0
        fill_vals = [pval(PB["fill"], p, idx) for p in FILL_PEERS]
        m1_vals = [pval(PB["M1"], p, idx) for p in M1_PEER_KEYS]
        peer_cells = [f"{pstr(PB['fill'], p, idx)} / {pstr(PB.get('M1'), p, idx)}"
                      for p in PEER_COLS]

        def add_row(floor, rows):
            n = len(rows)
            if n == 0:
                cells = [cls, floor, "0*", "-", "-", "-", "-", "-", "-", "-",
                         "-", "-", "-", "no"] + peer_cells
                lines.append("| " + " | ".join(cells) + " |")
                return
            s = stats(rows)
            mf, mm, mn, c3 = s
            sq_f = "⭐" if best_f is None or mf > best_f else SQUARE[lead_f]
            sq_m = "⭐" if best_m is None or mm > best_m else SQUARE[lead_m]
            win = mf > bgm and mf > grasp and mm >= WIN_M1 and c3 == 0
            cells = [cls, floor, f"{n}{'*' if n < 20 else ''}",
                     f"{sq_f}{mf:.3f}", f"{sq_m}{mm:.3f}", f"{mn:.3f}",
                     str(c3), str(rank(mf, fill_vals)), str(rank(mm, m1_vals)),
                     f"{mf - bgm:+.2f}", f"{mf - grasp:+.2f}", "-", "-",
                     "YES" if win else "no"] + peer_cells
            if win:
                wins.append(f"{cls} {floor}")
                lines.append("| " + " | ".join(f"**{c}**" for c in cells) + " |")
            else:
                lines.append("| " + " | ".join(cells) + " |")

        online = load_online(cls, "1.3")
        add_row("1.3", online)

        arcs = load_archives(cls)
        if not arcs:
            pending.append(cls)
            continue
        add_row(LABEL, {k: v["raw"] for k, v in arcs.items()})

        names = sorted(arcs)
        fronts = []
        for name in names:
            pool = [(v[0], v[1], v[2]) for v in arcs[name]["cands"]]
            raw = arcs[name]["raw"]
            if raw[3] == 0:  # champion joins the pool (control option)
                pool.append(raw[:3])
            fr = frontier(pool)
            if not fr:  # nothing validated: keep champion verbatim
                fr = [raw[:3]]
            fronts.append(fr)
            audit.write(f"{cls}\t{name}\tarch\t-\t-\t-\t-\t-\t"
                        f"{len(arcs[name]['cands'])}\n")

        # maxvol oracle: every instance at its max-fill validated candidate.
        oracle = {name: (fr[0][0], fr[0][1], fr[0][2], 0)
                  for name, fr in zip(names, fronts)}
        choice, feasible = greedy_select(fronts, OFFLINE_M1)
        sel = {}
        for name, fr, ci in zip(names, fronts, choice):
            fill, m1, m2 = fr[ci]
            sel[name] = (fill, m1, m2, 0)
            audit.write(f"{cls}\t{name}\tsel1.20\t{fill:.4f}\t{m1:.4f}\t"
                        f"{m2:.4f}\t0\t{m1:.3f}\t{len(fr)}\n")
        audit.write(f"{cls}\t-\toracle\t{sum(v[0] for v in oracle.values())/len(oracle):.4f}"
                    f"\t{sum(v[1] for v in oracle.values())/len(oracle):.4f}\t-\t-\t-\t-\n")

        add_row("sel1.20", sel)
        add_row("maxvol", oracle)
        s_or = stats(oracle)
        print(f"NOTE {cls}: greedy feasible={feasible} "
              f"(sel mean M1 {stats(sel)[1]:.3f} vs target {OFFLINE_M1}); "
              f"oracle mean fill {s_or[0]:.3f} / M1 {s_or[1]:.3f}",
              file=sys.stderr)
    audit.close()

    print("\n".join(lines))
    if pending:
        print(f"\n!! pending, no archive data yet: {', '.join(pending)}")
    if wins:
        print(f"\nWIN CANDIDATE (offline selection): {', '.join(wins)} - fill > BGM2003 "
              "and GRASP_MO and M1 >= 1.14 and C3 = 0.")
    print("\nlegend: 1.3 = SALVO online sample (results_moop, reference); "
          "1.3-a500 = raw sample of the archive run (check, selection missing); "
          "sel1.20 = offline greedy selection: for each instance, from within cands[] "
          "under the condition m1 >= floor_i the highest volume; per-instance floors "
          "maximize the class-mean fill, constraint class-mean M1 >= 1.20 "
          "(1.14 to the gate buffer); maxvol = M1 record when there is no upper bound (oracle); "
          "cands[] engine's own frozen predicate validated + here "
          "re-checked against c3_violations; peer cells 'fill / M1' "
          f"(Ramos 2015 Table 2.7/2.8, asof {PB.get('asof')}); ⭐ = we are CLASS first in the metric; "
          "M2 low good; n* = cell did not complete. Audit: "
          f"{os.path.basename(AUDIT)}")


if __name__ == "__main__":
    main()
