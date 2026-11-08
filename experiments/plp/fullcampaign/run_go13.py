#!/usr/bin/env python3
"""GO13 orchestrator (GO13_DESIGN.md, design frozen cp-183; runs when the
family ladder reaches GO13): randomized multi-start + tabu over the frozen
CLI knob space of the LOCKED deterministic engine.

The engine (stack/plp_stack, md5 12a917d0a3675e6033197c717516be02) is NEVER
modified and stays RNG-free; all randomness lives here and only here.
numpy default_rng(seed=13) (frozen) -> the same seed yields the identical
K-vector sequence per instance (reproducibility lock).

Frozen knob space (GO13_DESIGN.md; all existing CLI flags; max-bl fixed
8000; order=input BANNED):
  band {0.005,0.010,0.015} emit-band {0.015,0.02,0.03}
  emit-m1-floor {2.02,2.10,off->0} min-fr {98,96,93,90} min-ns {3,4,5,6}
  archive {64,128} stage-split {1:2,1:3} scoring {fsr-band,off}  (K=60)

TABU (frozen): a fresh draw must have Hamming distance > 1 on the discrete
grid from EACH of the last 8 drawn vectors of the same instance; otherwise
re-draw. Draws are also without replacement per instance. Decisions recorded
in ledger go13_tabu_<instance>.json.

OUTPUT DISCIPLINE: each draw writes its own JSON under
results_guide/GO13_<stage>/<inst>/draw###.json; the frozen dual-floor
selector (select_go5.py --go13) ingests them; no new selector math.

Launch: env STAGE=pilot COUNT=10 POOL=10 TLIMIT=600 [K=60] [SEED=13]
[DIRBASE=...] python run_go13.py   (detached nohup; resume-safe: existing
non-empty draw JSONs are skipped; failed runs retried on a second pass).
"""
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

MD5_WANT = "12a917d0a3675e6033197c717516be02"
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
BIN = os.path.join(ROOT, "stack", "plp_stack")
INST_DIR = os.path.join(ROOT, "data", "instances_full")

BANDS = (0.005, 0.010, 0.015)
EMIT_BANDS = (0.015, 0.02, 0.03)
EMIT_M1_FLOORS = (2.02, 2.10, 0.0)  # 0.0 disables the floor (plp_stack.cpp:959)
MIN_FRS = (98.0, 96.0, 93.0, 90.0)
MIN_NSS = (3, 4, 5, 6)
ARCHIVES = (64, 128)
SPLITS = ("1:2", "1:3")
SCORINGS = ("fsr-band", "off")  # design "none" == engine "off" (plp_stack.cpp:954)
SPACE = list(itertools.product(BANDS, EMIT_BANDS, EMIT_M1_FLOORS, MIN_FRS,
                               MIN_NSS, ARCHIVES, SPLITS, SCORINGS))
assert len(SPACE) == 3456

STAGE = os.environ.get("STAGE", "pilot")
COUNT = int(os.environ.get("COUNT", "10"))
POOL = int(os.environ.get("POOL", "10"))
TLIMIT = os.environ.get("TLIMIT", "600")
K = int(os.environ.get("K", "60"))
SEED = int(os.environ.get("SEED", "13"))
DIRBASE = os.environ.get("DIRBASE", os.path.join(BASE, "results_guide"))
LOG = os.environ.get("LOG", os.path.join(BASE, "logs", "go13_%s.log" % STAGE))
TABU_HORIZON = 8


def log(msg):
    line = "%s %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def md5_now():
    h = hashlib.md5()
    with open(BIN, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flags_of(vec):
    band, eband, m1f, mfr, mns, arch, split, scoring = vec
    return ["--band", str(band), "--emit-band", str(eband),
            "--emit-m1-floor", str(m1f), "--min-fr", str(int(mfr)),
            "--min-ns", str(mns), "--archive", str(arch),
            "--stage-split", split, "--scoring", scoring,
            "--max-bl", "8000"]


def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def draw_vectors(inst_name, rng):
    """K vectors per instance: without replacement + tabu(Hamming<=1, last 8)."""
    drawn, ledger = [], []
    n = len(SPACE)
    for idx in range(K):
        redraws = 0
        while True:
            cand = SPACE[int(rng.integers(n))]
            if cand in drawn:
                redraws += 1
                continue
            if any(hamming(cand, last) <= 1 for last in drawn[-TABU_HORIZON:]):
                redraws += 1
                continue
            break
        drawn.append(cand)
        ledger.append({"draw": idx, "vector": list(cand), "redraws": redraws})
    lp = os.path.join(BASE, "go13_tabu_%s.json" % inst_name)
    with open(lp, "w") as f:
        json.dump({"seed": SEED, "k": K, "tabu_horizon": TABU_HORIZON,
                   "draws": ledger}, f, indent=1)
    return drawn


def run_draw(inst_path, inst_name, idx, vec, dirpath):
    out = os.path.join(dirpath, "draw%03d.json" % idx)
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        return True
    cmd = [BIN, inst_path, "--tlimit", str(TLIMIT), "--json"] + flags_of(vec)
    with open(out, "w") as fout:
        err = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE)
    if err.returncode != 0:
        log("FAIL %s draw%03d rc=%d %s" % (inst_name, idx, err.returncode,
                                            err.stderr.decode()[:120]))
        try:
            os.remove(out)
        except OSError:
            pass
        return False
    return True


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    m = md5_now()
    if m != MD5_WANT:
        log("ABORT md5 mismatch %s want %s" % (m, MD5_WANT))
        sys.exit(1)
    log("md5 pre-lock OK %s | STAGE=%s COUNT=%d K=%d SEED=%d POOL=%d TLIMIT=%s"
        % (m, STAGE, COUNT, K, SEED, POOL, TLIMIT))

    instances = []
    for n in range(1, COUNT + 1):
        name = "BR1_%03d" % n
        path = os.path.join(INST_DIR, name + ".txt")
        if not os.path.isfile(path):
            log("ABORT missing %s" % path)
            sys.exit(1)
        instances.append((name, path))

    jobs = []  # (inst_name, path, idx, vec, dirpath)
    for name, path in instances:
        rng = np.random.default_rng(SEED)  # per-instance stream from frozen seed
        vecs = draw_vectors(name, rng)
        dirpath = os.path.join(DIRBASE, "GO13_%s" % STAGE, name)
        os.makedirs(dirpath, exist_ok=True)
        for idx, vec in enumerate(vecs):
            jobs.append((name, path, idx, vec, dirpath))
    log("GO13 %s planned: %d runs (%d instances x K=%d)"
        % (STAGE, len(jobs), len(instances), K))

    def work(job):
        name, path, idx, vec, dirpath = job
        m0 = md5_now()
        if m0 != MD5_WANT:
            log("ABORT md5 pre-draw mismatch %s" % m0)
            sys.exit(1)
        ok = run_draw(path, name, idx, vec, dirpath)
        if md5_now() != MD5_WANT:
            log("ABORT md5 post-draw mismatch")
            sys.exit(1)
        return ok

    from concurrent.futures import ThreadPoolExecutor
    for attempt in (1, 2):  # second pass retries failures (resume-safe)
        todo = [j for j in jobs
                if not (os.path.isfile(os.path.join(j[4], "draw%03d.json" % j[2]))
                        and os.path.getsize(os.path.join(j[4], "draw%03d.json" % j[2])) > 0)]
        if not todo:
            break
        log("pass %d: %d runs" % (attempt, len(todo)))
        with ThreadPoolExecutor(max_workers=POOL) as ex:
            results = list(ex.map(work, todo))
        log("pass %d done: %d/%d ok" % (attempt, sum(results), len(todo)))

    total = sum(1 for j in jobs
                if os.path.isfile(os.path.join(j[4], "draw%03d.json" % j[2]))
                and os.path.getsize(os.path.join(j[4], "draw%03d.json" % j[2])) > 0)
    log("GO13 %s runs: %d/%d" % (STAGE, total, len(jobs)))
    if total != len(jobs):
        log("GO13_%s_INCOMPLETE" % STAGE)
        sys.exit(1)
    log("GO13_%s_COMPLETE" % STAGE)


if __name__ == "__main__":
    main()
