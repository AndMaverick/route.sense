"""Deterministic failure simulation and traffic replay for the gateway.

Providers have quality, cost, latency, a background failure rate and scripted outage windows. Traffic is a list of
timestamped requests that can be saved to and loaded from JSONL, so the same recorded traffic can be replayed against
different routing configurations. Time is simulated, never read from a clock, and every draw comes from a seeded
``random.Random``, so a run is exactly repeatable.
"""
from __future__ import annotations

import heapq
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from .gateway import CapacityError, Gateway
from .router import ArmSpec, NoEligibleArm


@dataclass(frozen=True)
class Provider:
    name: str
    quality: float = 0.9
    cost: float = 1.0
    latency: float = 1.0
    fail_rate: float = 0.0
    outages: tuple[tuple[float, float], ...] = ()  # (start, end) simulated times when every call fails
    slow: tuple[tuple[float, float, float], ...] = ()  # (start, end, latency multiplier)
    tags: frozenset[str] = frozenset({"text"})
    knee: int = 1 << 30  # concurrent calls above which latency degrades
    congestion: float = 0.0  # added latency multiplier per concurrent call above the knee

    def down(self, t: float) -> bool:
        return any(a <= t < b for a, b in self.outages)

    def latency_at(self, t: float) -> float:
        m = 1.0
        for a, b, k in self.slow:
            if a <= t < b:
                m *= k
        return self.latency * m


@dataclass(frozen=True)
class Request:
    t: float
    require: tuple[str, ...] = ()
    context: str | None = None


def poisson_traffic(n: int, rate: float, seed: int = 1, *, require: tuple[str, ...] = ()) -> list[Request]:
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(Request(round(t, 6), require))
    return out


def traffic_to_jsonl(reqs: Sequence[Request]) -> str:
    return "".join(json.dumps({"t": r.t, "require": list(r.require), "context": r.context}) + "\n" for r in reqs)


def traffic_from_jsonl(text: str) -> list[Request]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        if not isinstance(d.get("t"), (int, float)) or not math.isfinite(d["t"]):
            raise ValueError(f"line {i}: bad timestamp")
        out.append(Request(float(d["t"]), tuple(d.get("require", ())), d.get("context")))
    if any(b.t < a.t for a, b in zip(out, out[1:], strict=False)):
        raise ValueError("traffic must be in time order")
    return out


@dataclass
class ChaosResult:
    total: int = 0
    served: int = 0
    failed: int = 0  # requests that never got a successful answer
    shed: int = 0  # requests refused for lack of an eligible or free arm
    attempts: int = 0
    cost: float = 0.0
    latencies: list[float] = field(default_factory=list, repr=False)
    by_arm: dict[str, int] = field(default_factory=dict)

    @property
    def availability(self) -> float:
        return self.served / self.total if self.total else 1.0

    def percentile(self, p: float) -> float:
        if not self.latencies:
            return 0.0
        xs = sorted(self.latencies)
        return xs[min(len(xs) - 1, math.ceil(p * len(xs)) - 1)]

    def summary(self) -> dict[str, float | int | dict[str, int]]:
        return {"total": self.total, "served": self.served, "failed": self.failed, "shed": self.shed, "attempts": self.attempts,
                "availability": round(self.availability, 4), "cost": round(self.cost, 4), "p50": round(self.percentile(0.5), 4),
                "p95": round(self.percentile(0.95), 4), "by_arm": dict(sorted(self.by_arm.items()))}


def simulate(gateway: Gateway, providers: Sequence[Provider], traffic: Sequence[Request], *, seed: int = 1, retries: int = 1) -> ChaosResult:
    """Replay ``traffic`` against ``gateway`` with simulated time. Calls hold a capacity slot until their simulated finish time.
    A failed call is retried up to ``retries`` times (re-routed, so breakers and learning apply). Returns aggregate results."""
    rng = random.Random(seed)
    prov = {p.name: p for p in providers}
    res = ChaosResult()
    pending: list[tuple[float, int, object, float, float, bool]] = []  # (finish, tiebreak, lease, quality, cost, ok), latency in field
    pend_lat: dict[int, float] = {}
    counter = 0

    def drain(upto: float) -> None:
        while pending and pending[0][0] <= upto:
            _, k, lease, q, c, ok = heapq.heappop(pending)
            gateway.complete(lease, q, c, latency=pend_lat.pop(k), ok=ok)  # type: ignore[arg-type]

    for req in traffic:
        res.total += 1
        drain(req.t)
        t, spent_latency, answered = req.t, 0.0, False
        for attempt in range(retries + 1):
            try:
                lease = gateway.route(require=req.require)
            except (CapacityError, NoEligibleArm):
                break
            p = prov[lease.arm]
            res.attempts += 1
            over = max(0, gateway.inflight.get(lease.arm, 0) - p.knee)
            lat = p.latency_at(t) * (1.0 + p.congestion * over) * (0.8 + 0.4 * rng.random())
            ok = not p.down(t) and rng.random() >= p.fail_rate
            q = (1.0 if rng.random() < p.quality else 0.0) if ok else 0.0
            counter += 1
            pend_lat[counter] = lat
            heapq.heappush(pending, (t + lat, counter, lease, q, p.cost, ok))
            res.cost += p.cost
            res.by_arm[p.name] = res.by_arm.get(p.name, 0) + 1
            spent_latency += lat
            t += lat
            if ok:
                answered = True
                break
            drain(t)
        if answered:
            res.served += 1
            res.latencies.append(spent_latency)
        elif res.attempts and spent_latency > 0:
            res.failed += 1
        else:
            res.shed += 1
    drain(math.inf)
    return res


def gateway_for(providers: Sequence[Provider], path: str = ":memory:", **kwargs: object) -> Gateway:
    specs = [ArmSpec(p.name, p.tags, cost_hint=p.cost, latency_hint=p.latency) for p in providers]
    return Gateway(path, specs, **kwargs)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ConfigScore:
    name: str
    availability: float
    cost: float
    p95: float
    runs: int

    def as_dict(self) -> dict[str, float | int | str]:
        return {"name": self.name, "availability": round(self.availability, 4), "cost": round(self.cost, 4), "p95": round(self.p95, 4), "runs": self.runs}


def evaluate(configs: dict[str, dict[str, object]], providers: Sequence[Provider], traffic: Sequence[Request], seeds: Sequence[int] = (1, 2, 3),
             *, retries: int = 1) -> list[ConfigScore]:
    """Run each gateway configuration (keyword arguments for ``gateway_for``) over the same traffic and several seeds.
    Returns mean availability, mean cost per request and mean p95 latency, best availability first. Every run is
    deterministic, so the same inputs give the same table."""
    out = []
    for name, kw in configs.items():
        av = co = p95 = 0.0
        for seed in seeds:
            r = simulate(gateway_for(providers, **kw), providers, traffic, seed=seed, retries=retries)  # type: ignore[arg-type]
            av += r.availability
            co += r.cost / max(r.total, 1)
            p95 += r.percentile(0.95)
        n = len(seeds)
        out.append(ConfigScore(name, av / n, co / n, p95 / n, n))
    return sorted(out, key=lambda s: (-s.availability, s.cost, s.name))
