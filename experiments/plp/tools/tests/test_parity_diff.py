import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # experiments/plp/tools


def run_diff(tmp_path, gpu, cpu):
    g, c = tmp_path / "gpu.json", tmp_path / "cpu.json"
    g.write_text(json.dumps(gpu))
    c.write_text(json.dumps(cpu))
    return subprocess.run([sys.executable, str(HERE / "parity_diff.py"), str(g), str(c)],
                          capture_output=True, text=True)


BASE = {"n_boxes": 2, "volume_cm3": 1000, "stability_score": 0.5,
        "fallback": False, "n_passes": 1, "time_s": 0.123, "seed": 0,
        "placements": [[0, 0, 0, 10, 10, 10, 0], [1, 10, 0, 0, 5, 5, 5]]}


def test_identical_passes_even_with_different_time_s(tmp_path):
    g, c = json.loads(json.dumps(BASE)), json.loads(json.dumps(BASE))
    g["time_s"] = 0.456  # machine-dependent, excluding
    r = run_diff(tmp_path, g, c)
    assert r.returncode == 0 and "PARITY: PASS" in r.stdout


def test_element_mismatch_reports_first_index_and_count(tmp_path):
    g, c = json.loads(json.dumps(BASE)), json.loads(json.dumps(BASE))
    g["placements"][1][3] = 99  # 2. placement's z
    r = run_diff(tmp_path, g, c)
    assert r.returncode == 1
    assert "first mismatch placement[1]" in r.stdout
    assert "1 of 2 differ" in r.stdout


def test_count_mismatch(tmp_path):
    g, c = json.loads(json.dumps(BASE)), json.loads(json.dumps(BASE))
    g["placements"].pop()
    g["n_boxes"] = 1
    r = run_diff(tmp_path, g, c)
    assert r.returncode == 1
    assert "count: gpu=1 cpu=2" in r.stdout


def test_field_mismatch(tmp_path):
    g, c = json.loads(json.dumps(BASE)), json.loads(json.dumps(BASE))
    g["stability_score"] = 0.5000000000000001  # bit-exact: difference = FAIL
    r = run_diff(tmp_path, g, c)
    assert r.returncode == 1 and "stability_score" in r.stdout
