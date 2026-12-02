import json
import os
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time

import pytest

from route_sense.gateway import SCHEMA_VERSION, Gateway

from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
WORKER = textwrap.dedent("""
    import sys
    from route_sense.gateway import Gateway
    g = Gateway(sys.argv[1], checkpoint_every=0)
    n = int(sys.argv[2])
    done = 0
    while n < 0 or done < n:
        l = g.route()
        g.complete(l, 1.0 if (done + len(l.arm)) % 3 else 0.0, 0.1, latency=0.1, ok=(done % 7 != 0))
        done += 1
        if n < 0:
            print(done, flush=True)
    print("done", done, flush=True)
""")


def state(g):
    return json.dumps(g.router.to_dict(), sort_keys=True)


def spawn(db, n):
    return subprocess.Popen([sys.executable, "-c", WORKER, str(db), str(n)], stdout=subprocess.PIPE, text=True,
                            env={**os.environ, "PYTHONPATH": ROOT})


def test_concurrent_processes_with_one_sigkilled_mid_write(tmp_path):
    db = tmp_path / "mp.db"
    Gateway(db, ["a", "b", "c"], trip_after=3, cooldown=10, checkpoint_every=0).close()
    workers = [spawn(db, 120) for _ in range(3)]
    victim = spawn(db, -1)
    victim.stdout.readline()
    time.sleep(0.3)
    victim.send_signal(signal.SIGKILL)
    victim.wait()
    finished = 0
    for w in workers:
        out = w.communicate(timeout=120)[0]
        assert w.returncode == 0, out
        finished += int(out.split()[-1])
    assert finished == 360
    con = sqlite3.connect(db)
    seqs = [r[0] for r in con.execute("SELECT seq FROM events ORDER BY seq")]
    assert seqs == list(range(1, len(seqs) + 1))  # no gaps, no duplicates
    kinds = [r[0] for r in con.execute("SELECT kind FROM events ORDER BY seq")]
    assert len({r[0] for r in con.execute("SELECT writer FROM events")}) >= 3
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    g = Gateway(db)
    assert g.router.rounds == kinds.count("U") >= 360 and g.router.selections == kinds.count("S")
    live = state(g)
    g.close()
    assert state(Gateway(db)) == live
    # a late process catches up on what others wrote
    g2, g3 = Gateway(db), Gateway(db)
    g2.complete(g2.route(), 1.0, 0.1)
    g3.complete(g3.route(), 1.0, 0.1)
    assert g3.router.rounds == g2.router.rounds + 1
    g3._sync()
    g2._db.execute("BEGIN IMMEDIATE"), g2._sync(), g2._db.execute("COMMIT")
    assert state(g2) == state(g3)


def test_upgrade_from_previous_journal_format(tmp_path):
    prev = tmp_path / "prev"
    prev.mkdir()
    res = subprocess.run(["git", "archive", "22bb20b"], cwd=ROOT, capture_output=True)
    if res.returncode:
        pytest.skip("commit 22bb20b (previous journal format) is not available in this checkout")
    tar = res.stdout
    subprocess.run(["tar", "-x", "-C", str(prev)], input=tar, check=True)
    db = tmp_path / "old.db"
    script = textwrap.dedent("""
        import json, sys
        from route_sense.gateway import Gateway
        g = Gateway(sys.argv[1], ["a", "b"], trip_after=2, cooldown=5, checkpoint_every=30)
        for i in range(100):
            l = g.route()
            g.complete(l, 1.0 if i % 3 else 0.0, 0.2, latency=0.1, ok=(i % 11 != 0))
        print(json.dumps(g.router.to_dict(), sort_keys=True))
    """)
    old_state = subprocess.run([sys.executable, "-c", script, str(db)], cwd=prev, env={**os.environ, "PYTHONPATH": str(prev)},
                               capture_output=True, text=True, check=True).stdout.strip()
    con = sqlite3.connect(db)
    assert "writer" not in [r[1] for r in con.execute("PRAGMA table_info(events)")]
    assert con.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone() is None
    con.close()
    g = Gateway(db)
    assert state(g) == old_state and g.replayed > 0
    con = sqlite3.connect(db)
    assert con.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()[0] == str(SCHEMA_VERSION)
    g.complete(g.route(), 1.0, 0.1)
    g.close()
    assert Gateway(db).router.rounds == 101


def test_newer_schema_is_refused(tmp_path):
    db = tmp_path / "n.db"
    Gateway(db, ["a"]).close()
    con = sqlite3.connect(db)
    con.execute("UPDATE meta SET v='99' WHERE k='schema_version'")
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="newer"):
        Gateway(db)
