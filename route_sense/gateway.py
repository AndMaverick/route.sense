"""A thread-safe routing gateway with per-arm capacity limits and a crash-safe SQLite (WAL) journal.

Every state change (a selection, an outcome) is appended to the journal inside one transaction before the call returns.
Recovery loads the last checkpoint and replays the journal through the same deterministic router, so a process killed at
any point comes back with exactly the state its last committed event produced. In-flight leases are not durable by design:
a lease whose process died is simply gone, and its capacity slot is free again after restart.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .aimd import AimdLimit
from .router import ArmSpec, NoEligibleArm, Router

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, body TEXT NOT NULL, writer INTEGER);
"""

SCHEMA_VERSION = 2  # 1: events(seq, kind, body), no version key. 2: adds events.writer and the schema_version key.


@dataclass(frozen=True)
class Lease:
    """A routed call in flight. Pass it back to ``Gateway.complete`` exactly once."""

    id: int
    arm: str
    seq: int


class CapacityError(NoEligibleArm):
    """Every otherwise eligible arm is at its concurrency limit."""


class Gateway:
    def __init__(self, path: str | Path, arms: Sequence[str | ArmSpec] | None = None, *, capacity: dict[str, int] | None = None, adaptive: dict[str, Any] | None = None,
                 checkpoint_every: int = 500, synchronous: str = "NORMAL", **router_kwargs: Any) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(f"PRAGMA synchronous={'FULL' if synchronous.upper() == 'FULL' else 'NORMAL'}")
        self._db.execute("PRAGMA busy_timeout=30000")
        self._db.executescript(_SCHEMA)
        self._upgrade()
        self.capacity = dict(capacity or {})
        self.adaptive = {a: AimdLimit(**cfg) for a, cfg in (adaptive or {}).items()}  # per-arm AIMD limits, in memory only
        self.checkpoint_every = checkpoint_every
        self.inflight: dict[str, int] = {}
        self._leases: dict[int, Lease] = {}
        self._next_lease = 1
        self.replayed = 0
        self.router = self._recover(arms, router_kwargs)

    # ------------------------------------------------------------------------------------------------ durability
    def _meta(self, k: str) -> str | None:
        row = self._db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def _upgrade(self) -> None:
        """Bring an older journal up to ``SCHEMA_VERSION`` in one transaction. A newer journal is refused, not guessed at."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            raw = self._meta("schema_version")
            version = int(raw) if raw is not None else 1
            if version > SCHEMA_VERSION:
                raise ValueError(f"journal schema {version} is newer than this code ({SCHEMA_VERSION})")
            if version < 2:
                cols = [r[1] for r in self._db.execute("PRAGMA table_info(events)")]
                if "writer" not in cols:
                    self._db.execute("ALTER TABLE events ADD COLUMN writer INTEGER")
            self._db.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def _sync(self) -> None:
        """Inside a write transaction: apply events other processes committed since this one last looked."""
        if int(self._meta("checkpoint_seq") or 0) > self._seq:
            self.router = self._recover(None, {})
            return
        for seq, kind, body in self._db.execute("SELECT seq, kind, body FROM events WHERE seq > ? ORDER BY seq", (self._seq,)).fetchall():
            self._apply(self.router, kind, json.loads(body))
            self._seq = seq

    def _recover(self, arms: Sequence[str | ArmSpec] | None, kwargs: dict[str, Any]) -> Router:
        snap = self._meta("checkpoint")
        if snap is None:
            if arms is None:
                raise ValueError("a new journal needs arms")
            router = Router(arms, **kwargs)
            self._db.execute("INSERT OR IGNORE INTO meta VALUES ('checkpoint', ?)", (json.dumps(router.to_dict()),))
            self._db.execute("INSERT OR IGNORE INTO meta VALUES ('checkpoint_seq', '0')")
            return self._recover(None, {})  # re-read, so two processes creating at once agree on the stored first state
        router = Router.from_dict(json.loads(snap))
        base = int(self._meta("checkpoint_seq") or 0)
        rows = self._db.execute("SELECT seq, kind, body FROM events WHERE seq > ? ORDER BY seq", (base,)).fetchall()
        for _, kind, body in rows:
            self._apply(router, kind, json.loads(body))
        self.replayed = len(rows)
        self._seq = rows[-1][0] if rows else base
        return router

    _seq = 0

    @staticmethod
    def _apply(router: Router, kind: str, b: dict[str, Any]) -> Any:
        if kind == "S":
            try:
                return router.select(**b)
            except NoEligibleArm:
                return None
        if kind == "U":
            return router.update(b["arm"], b["quality"], b["cost"], latency=b.get("latency"), ok=b.get("ok", True),
                                 context=b.get("context"))
        raise ValueError(f"unknown event kind {kind}")

    def _append(self, kind: str, body: dict[str, Any]) -> None:
        self._seq += 1
        self._db.execute("INSERT INTO events VALUES (?,?,?,?)", (self._seq, kind, json.dumps(body, sort_keys=True), os.getpid()))

    def checkpoint(self) -> None:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                self._db.execute("INSERT OR REPLACE INTO meta VALUES ('checkpoint', ?)", (json.dumps(self.router.to_dict()),))
                self._db.execute("INSERT OR REPLACE INTO meta VALUES ('checkpoint_seq', ?)", (str(self._seq),))
                self._db.execute("DELETE FROM events WHERE seq <= ?", (self._seq,))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def _abort(self, seq0: int) -> None:
        """Undo a half-done event: roll the transaction back and rebuild the router from the journal so memory matches disk."""
        try:
            self._db.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass
        self._seq = seq0
        self.router = self._recover(None, {})

    def _limit(self, arm: str) -> int:
        lim = self.capacity.get(arm, 1 << 30)
        return min(lim, self.adaptive[arm].slots) if arm in self.adaptive else lim

    def _maybe_checkpoint(self) -> None:
        if self.checkpoint_every and self._seq % self.checkpoint_every == 0:
            self.checkpoint()

    # ------------------------------------------------------------------------------------------------ routing
    def route(self, *, require: Iterable[str] = (), max_cost: float | None = None, max_latency: float | None = None) -> Lease:
        """Choose an arm, honouring constraints, breakers, budget and capacity. Raises ``CapacityError`` if only capacity blocks."""
        with self._lock:
            full = [a for a, n in self.inflight.items() if n >= self._limit(a)]
            body = {"require": sorted(require), "max_cost": max_cost, "max_latency": max_latency, "exclude": sorted(full)}
            if full and not self.router.eligible(body["require"], max_cost, max_latency, full):
                if self.router.eligible(body["require"], max_cost, max_latency):
                    raise CapacityError("every eligible arm is at capacity")
            seq0 = self._seq
            self._db.execute("BEGIN IMMEDIATE")
            try:
                self._sync()
                self._append("S", body)
                arm = self._apply(self.router, "S", body)
                self._db.execute("COMMIT")
            except BaseException:
                self._abort(seq0)
                raise
            if arm is None:
                raise NoEligibleArm("no arm satisfies the constraints")
            lease = Lease(self._next_lease, arm, self._seq)
            self._next_lease += 1
            self._leases[lease.id] = lease
            self.inflight[arm] = self.inflight.get(arm, 0) + 1
            return lease

    def complete(self, lease: Lease, quality: float, cost: float = 0.0, *, latency: float | None = None, ok: bool = True,
                 context: str | None = None) -> float:
        with self._lock:
            if lease.id not in self._leases:
                raise KeyError("unknown or already completed lease")
            body = {"arm": lease.arm, "quality": quality, "cost": cost, "latency": latency, "ok": ok, "context": context}
            seq0 = self._seq
            self._db.execute("BEGIN IMMEDIATE")
            try:
                self._sync()
                self._append("U", body)
                reward = self._apply(self.router, "U", body)
                self._db.execute("COMMIT")
            except BaseException:
                self._abort(seq0)
                raise
            del self._leases[lease.id]
            if lease.arm in self.adaptive:
                self.adaptive[lease.arm].observe(latency, ok)
            self.inflight[lease.arm] -= 1
            self._maybe_checkpoint()
            return reward

    def call(self, fn: Callable[[str], tuple[float, float, float | None, bool]], **constraints: Any) -> str:
        """Route, run ``fn(arm) -> (quality, cost, latency, ok)``, record the outcome. A raised exception records a failure."""
        lease = self.route(**constraints)
        try:
            q, c, lat, ok = fn(lease.arm)
        except Exception:
            self.complete(lease, 0.0, 0.0, ok=False)
            raise
        self.complete(lease, q, c, latency=lat, ok=ok)
        return lease.arm

    def close(self) -> None:
        with self._lock:
            self._db.close()
