import sqlite3
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def make_db(path: Path):
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (nameId INT, start INT, end INT);
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (nameId INT, start INT, end INT);
    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (srcKind INT, dstKind INT, bytes INT,
                                             start INT, end INT);
    -- nsys 2025.3.2 real schema: RUNTIME names VERSIONED (_vNNNN ending),
    -- MEMCPY the kind HOST=0 / DEVICE=2.
    INSERT INTO StringIds VALUES
        (1, 'cudaLaunchKernel_v7000'), (2, 'cudaDeviceSynchronize_v3020'),
        (3, 'cudaMemcpy_v3020');
    INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
        (1, 0, 1000000), (1, 1000000, 2000000),   -- 2 launch, total 2.0 ms
        (2, 0, 3000000),                            -- 1 sync, 3.0 ms
        (3, 0, 4000000);                            -- 1 memcpy, 4.0 ms
    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1, 0, 1300000000);  -- 1300 ms
    INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
        (0, 2, 512, 0, 2000000),   -- H2D: 1 copy, 512 B, 2 ms (HOST=0 -> DEVICE=2)
        (2, 0, 512, 0, 1000000);   -- D2H: 1 copy, 512 B, 1 ms (DEVICE=2 -> HOST=0)
    """)
    con.commit()
    con.close()


def test_breakdown_values(tmp_path):
    db = tmp_path / "run.sqlite"
    make_db(db)
    r = subprocess.run([sys.executable, str(HERE / "nsys_breakdown.py"),
                        str(db), "2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "cudaLaunchKernel: count/pass=1.00 api_ms/pass=1.000" in out
    assert "cudaDeviceSynchronize: count/pass=0.50 api_ms/pass=1.500" in out
    assert "kernel: ms/pass=650.000" in out
    assert "h2d: count=1 bytes=512" in out
    assert "d2h: count=1 bytes=512" in out
