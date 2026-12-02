import json
import sqlite3
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from route_sense import NoEligibleArm, Router
from route_sense.gateway import CapacityError, Gateway


def state(g):
    return json.dumps(g.router.to_dict(), sort_keys=True)


def drive(g, n, seed=1):
    import random
    rng = random.Random(seed)
    for _ in range(n):
        lease = g.route()
        ok = rng.random() > (0.5 if lease.arm == "b" else 0.05)
        g.complete(lease, 1.0 if ok else 0.0, 0.1 if lease.arm == "a" else 0.5, latency=rng.random(), ok=ok)


def test_recovery_equals_live_state(tmp_path):
    p = tmp_path / "g.db"
    g = Gateway(p, ["a", "b", "c"], trip_after=3, cooldown=10, checkpoint_every=0)
    drive(g, 300)
    live = state(g)
    g.close()
    g2 = Gateway(p)
    assert state(g2) == live and g2.replayed == 600


def test_checkpoint_compacts_and_recovers(tmp_path):
    p = tmp_path / "g.db"
    g = Gateway(p, ["a", "b"], checkpoint_every=50, budget=None)
    drive(g, 120)
    live = state(g)
    g.close()
    g2 = Gateway(p)
    assert state(g2) == live and g2.replayed < 100


def test_capacity_limits_and_release(tmp_path):
    g = Gateway(tmp_path / "g.db", ["a", "b"], capacity={"a": 1, "b": 1})
    l1, l2 = g.route(), g.route()
    assert {l1.arm, l2.arm} == {"a", "b"}
    with pytest.raises(CapacityError):
        g.route()
    g.complete(l1, 1.0, 0.0)
    assert g.route().arm == l1.arm
    with pytest.raises(KeyError):
        g.complete(l1, 1.0, 0.0)


def test_failed_update_leaves_journal_and_memory_consistent(tmp_path):
    p = tmp_path / "g.db"
    g = Gateway(p, ["a"])
    lease = g.route()
    with pytest.raises(ValueError):
        g.complete(lease, 1.0, -5.0)
    assert g.inflight["a"] == 1  # lease still open, retry allowed
    g.complete(lease, 1.0, 0.1)
    live = state(g)
    g.close()
    assert state(Gateway(p)) == live


def test_no_eligible_does_not_leak(tmp_path):
    g = Gateway(tmp_path / "g.db", ["a"])
    with pytest.raises(NoEligibleArm):
        g.route(require=["vision"])
    live = state(g)
    g.close()
    assert state(Gateway(tmp_path / "g.db")) == live


def test_concurrent_threads_conserve_counts(tmp_path):
    g = Gateway(tmp_path / "g.db", ["a", "b", "c"], capacity={"a": 2, "b": 2, "c": 2})
    done, errs = [], []

    def worker(k):
        try:
            for _ in range(60):
                while True:
                    try:
                        lease = g.route()
                        break
                    except CapacityError:
                        time.sleep(0.0005)
                assert g.inflight[lease.arm] <= 2
                g.complete(lease, 1.0, 0.1)
                done.append(1)
        except Exception as e:  # pragma: no cover
            errs.append(e)

    ts = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and len(done) == 480
    assert sum(g.router.pulls.values()) == 480 and sum(g.inflight.values()) == 0
    live = state(g)
    g.close()
    assert state(Gateway(tmp_path / "g.db")) == live


CHILD = textwrap.dedent("""
    import sys
    from route_sense.gateway import Gateway
    g = Gateway(sys.argv[1], ["a", "b", "c"], trip_after=2, cooldown=5, checkpoint_every=40)
    print("ready", flush=True)
    i = 0
    while True:
        l = g.route()
        g.complete(l, 1.0 if (i * 7 + len(l.arm)) % 5 else 0.0, 0.1, latency=0.2, ok=(i % 9 != 0))
        i += 1
""")


def test_sigkill_recovery(tmp_path):
    p = tmp_path / "k.db"
    for round_no in range(3):
        proc = subprocess.Popen([sys.executable, "-c", CHILD, str(p)], stdout=subprocess.PIPE, text=True,
                                env={**os.environ, "PYTHONPATH": os.getcwd()})
        assert proc.stdout.readline().strip() == "ready"
        time.sleep(0.4)
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        g = Gateway(p)
        # recovered state is consistent: replaying the same journal twice gives the same router, and it is usable
        first = state(g)
        g.close()
        g = Gateway(p)
        assert state(g) == first
        assert g.router.rounds > 0 or round_no == 0
        lease = g.route()
        g.complete(lease, 1.0, 0.1)
        g.close()
    g = Gateway(p)
    assert g.router.rounds > 0 and sum(g.router.pulls.values()) == g.router.rounds


class FlakyDb:
    """Wraps the sqlite connection and fails the Nth COMMIT, to test that memory and journal stay in step."""

    def __init__(self, db, fail_at):
        self.db, self.fail_at, self.commits = db, fail_at, 0

    def execute(self, sql, *a):
        if sql == "COMMIT":
            self.commits += 1
            if self.commits == self.fail_at:
                self.db.execute("ROLLBACK")
                raise sqlite3.OperationalError("injected commit failure")
        return self.db.execute(sql, *a)

    def executescript(self, sql):
        return self.db.executescript(sql)

    def close(self):
        self.db.close()


def test_commit_failure_injection_keeps_memory_equal_to_disk(tmp_path):
    import random
    rng = random.Random(11)
    for fail_at in (1, 2, 5, 17, 40):
        p = tmp_path / f"f{fail_at}.db"
        g = Gateway(p, ["a", "b", "c"], trip_after=2, cooldown=4, checkpoint_every=0)
        g._db = FlakyDb(g._db, fail_at)
        open_leases = []
        for _ in range(60):
            try:
                if open_leases and rng.random() < 0.5:
                    g.complete(open_leases.pop(), rng.random(), 0.1, ok=rng.random() > 0.2)
                else:
                    open_leases.append(g.route())
            except sqlite3.OperationalError:
                pass
            # after every operation, the in-memory router must equal what the journal alone reconstructs
            check = Gateway.__new__(Gateway)
            check._db = g._db.db
            check._lock = g._lock
            check.replayed = 0
            assert state(g) == json.dumps(Gateway._recover(check, None, {}).to_dict(), sort_keys=True)
        g.close()


def test_random_operation_sequences_recover_exactly(tmp_path):
    import random
    for seed in range(12):
        rng = random.Random(seed)
        p = tmp_path / f"r{seed}.db"
        g = Gateway(p, ["a", "b", "c"], trip_after=rng.randint(0, 3), cooldown=rng.randint(1, 8), discount=rng.choice([1.0, 0.95]),
                    checkpoint_every=rng.choice([0, 7, 25]), capacity={"a": 2}, budget=None)
        leases = []
        for _ in range(150):
            r = rng.random()
            try:
                if leases and r < 0.5:
                    g.complete(leases.pop(rng.randrange(len(leases))), rng.random(), rng.random() * 0.3,
                               latency=rng.random(), ok=rng.random() > 0.25)
                elif r < 0.9:
                    leases.append(g.route(max_cost=rng.choice([None, 0.2])))
                else:
                    g.checkpoint()
            except (NoEligibleArm, ValueError):
                pass
        live = state(g)
        g.close()
        assert state(Gateway(p)) == live, seed
