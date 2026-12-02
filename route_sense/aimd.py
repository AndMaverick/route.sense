"""Adaptive concurrency limits per arm, from observed latency (additive increase, multiplicative decrease).

A limit grows by ``increase`` per fast success and is multiplied by ``decrease`` when a call fails or its latency exceeds
``target`` times the arm's latency baseline (the minimum decayed-quantile latency seen). Limits stay in [``floor``, ``ceiling``].
Pure and clock-free: the caller supplies latencies, so the behaviour is deterministic and testable.
"""
from __future__ import annotations

from .estimators import DecayedQuantiles


class AimdLimit:
    def __init__(self, initial: float = 4.0, *, floor: float = 1.0, ceiling: float = 64.0, increase: float = 0.5, decrease: float = 0.7,
                 target: float = 2.0, window: int = 64) -> None:
        if not (0 < floor <= initial <= ceiling) or not 0 < decrease < 1 or increase <= 0 or target <= 1:
            raise ValueError("invalid AIMD parameters")
        self.limit, self.floor, self.ceiling = float(initial), floor, ceiling
        self.increase, self.decrease, self.target = increase, decrease, target
        self.lat = DecayedQuantiles(0.98, window)
        self.baseline: float | None = None
        self.decreases = 0

    @property
    def slots(self) -> int:
        return max(int(self.limit), int(self.floor))

    def observe(self, latency: float | None, ok: bool = True) -> None:
        if latency is not None and ok:
            self.lat.add(latency)
            m = self.lat.quantile(0.5)
            if m is not None:
                self.baseline = m if self.baseline is None else min(self.baseline, m)
        slow = latency is not None and self.baseline is not None and latency > self.target * self.baseline
        if not ok or slow:
            self.limit = max(self.floor, self.limit * self.decrease)
            self.decreases += 1
        else:
            self.limit = min(self.ceiling, self.limit + self.increase / max(self.limit, 1.0))
