#!/usr/bin/env python3
"""Fetch the FULL Bischoff-Ratcliff family: classes BR1-BR15, all 100 instances each.

Purpose (cp-158): measure our method's fill, M1 and M2 on exactly the instance
set the published comparison tables (Ramos 2015, Tables 2.7/2.8/2.9) use, so a
literature comparison table can be built on identical ground (no sampling,
no cherry-picking).

Source is byte-identical to the single-instance fetches already used in the
paper: kcliu2/CLP-Datasets pinned commit df203ba. Every emitted instance file
must round-trip through the strict thpack parser (plp/parser.py); a sha256
manifest is written for provenance (same rule as the _050 provenance checks).

Usage (from experiments/plp/data/):
    python fetch_br_family_full.py

Output:
    instances_full/BR{c}_{NNN}.txt   (NNN = 1-based instance index, zero padded)
    instances_full/MANIFEST.json     (sha256 + parser validation record)
"""

import hashlib
import json
import os
import sys
import urllib.request

sys.path.insert(0, "..")  # experiments/plp for `plp` package
from plp.parser import parse  # strict thpack parser (same grammar as C++ side)

COMMIT = "df203baa2a7d1e34f0c6db036cd162c94928aad1"
BASE = f"https://raw.githubusercontent.com/kcliu2/CLP-Datasets/{COMMIT}/BR/original"
CLASSES = list(range(1, 16))
OUT_DIR = "instances_full"


def split_instances(text):
    """Split one BR{c}.txt file into its 100 verbatim instance blocks."""
    lines = [l for l in text.splitlines() if l.strip()]
    p = int(lines[0].split()[0])
    pos, blocks = 1, []
    for _ in range(p):
        start = pos
        pos += 1                              # problem line
        pos += 1                              # container line
        n = int(lines[pos].split()[0]); pos += 1
        pos += n                              # item lines
        blocks.append("\n".join(lines[start:pos]))
    assert pos == len(lines), "trailing lines"
    return blocks


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = {
        "source": BASE,
        "commit": COMMIT,
        "classes": CLASSES,
        "instances_per_class": 100,
        "instances": {},
    }
    total = 0
    for c in CLASSES:
        url = f"{BASE}/BR{c}.txt"
        raw = urllib.request.urlopen(url, timeout=60).read().decode()
        blocks = split_instances(raw)
        if len(blocks) != 100:
            raise SystemExit(f"BR{c}: expected 100 instances, got {len(blocks)}")
        for i, block in enumerate(blocks, start=1):
            # Normalize whitespace per line: upstream lines carry leading
            # spaces; the paper's byte-verified _050 files use single-space
            # normalization (same tokens, same parser semantics).
            norm = "\n".join(" ".join(l.split()) for l in block.splitlines())
            out = "1\n" + norm + "\n"
            insts = parse(out)                # strict validation
            assert len(insts) == 1, f"BR{c}#{i}: parser did not accept block"
            name = f"BR{c}_{i:03d}"
            path = os.path.join(OUT_DIR, f"{name}.txt")
            with open(path, "w") as f:
                f.write(out)
            digest = hashlib.sha256(out.encode()).hexdigest()
            manifest["instances"][name] = {
                "sha256": digest,
                "class": c,
                "index": i,
            }
            total += 1
        print(f"BR{c}: 100 instances OK")
    with open(os.path.join(OUT_DIR, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(f"TOTAL {total} instances -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
