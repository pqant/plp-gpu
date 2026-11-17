import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # experiments/plp/tools

STUB_OK = '''#!/{py}
import json, sys
a = sys.argv
t = float(a[a.index("--time") + 1])
print(json.dumps({{"n_passes": int(1000 + 1000 * t), "time_s": t}}))
'''

STUB_GARBAGE = '''#!/{py}
print("not json")
'''

STUB_FLAT = '''#!/{py}
print('{{"n_passes": 1000, "time_s": 5.0}}')
'''


def make_stub(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body.format(py=sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def run_bench(tmp_path, stub, reps="3"):
    return subprocess.run(
        [sys.executable, str(HERE / "bench_pass.py"), "FAKE", reps,
         "--bin", stub, "--out", str(tmp_path / "out")],
        capture_output=True, text=True)


def test_two_point_c_ms(tmp_path):
    r = run_bench(tmp_path, make_stub(tmp_path, "ok", STUB_OK))
    assert r.returncode == 0, r.stderr
    assert "BENCH SUMMARY: median_ms=1.0" in r.stdout  # (15-5)*1000/(16000-6000)
    assert "n=3" in r.stdout


def test_garbage_output_fails_loudly(tmp_path):
    r = run_bench(tmp_path, make_stub(tmp_path, "bad", STUB_GARBAGE))
    assert r.returncode == 1
    assert "BENCH FAIL" in r.stderr


def test_small_n_delta_fails(tmp_path):
    r = run_bench(tmp_path, make_stub(tmp_path, "flat", STUB_FLAT))
    assert r.returncode == 1
    assert "delta" in r.stderr
