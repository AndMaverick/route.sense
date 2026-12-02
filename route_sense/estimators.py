"""Historical performance estimators with forgetting: a decayed Beta posterior for quality, a decayed weighted quantile
estimator for latency and cost, and a router that feeds them and a Thompson policy that uses them.

Decay is applied per recorded outcome (all arms age together), the same convention as ``Router(discount=...)``.
"""
from __future__ import annotations

import random
from collections import deque
from typing import Any

from .policies import Policy
from .router import Router


class DecayedBeta:
    """Beta(a, b) posterior over a success probability. Observations in [0, 1] add x to ``a`` and 1 - x to ``b`` (a soft
    Bernoulli), and ``age`` multiplies the evidence (not the prior) by the decay, so old evidence fades back to the prior."""

    def __init__(self, a0: float = 1.0, b0: float = 1.0) -> None:
        self.a0, self.b0, self.a, self.b = a0, b0, 0.0, 0.0

    def add(self, x: float) -> None:
        if not 0.0 <= x <= 1.0:
            raise ValueError("observation must be in [0, 1]")
        self.a += x
        self.b += 1.0 - x

    def age(self, decay: float) -> None:
        self.a *= decay
        self.b *= decay

    @property
    def mean(self) -> float:
        return (self.a0 + self.a) / (self.a0 + self.b0 + self.a + self.b)

    @property
    def var(self) -> float:
        s = self.a0 + self.b0 + self.a + self.b
        return (self.a0 + self.a) * (self.b0 + self.b) / (s * s * (s + 1.0))

    def sample(self, rng: random.Random) -> float:
        return rng.betavariate(self.a0 + self.a, self.b0 + self.b)


class DecayedQuantiles:
    """Weighted quantiles over the last ``max_samples`` observations, the i-th most recent weighted ``decay ** i``.
    The quantile is the smallest value whose cumulative weight reaches ``p`` of the total (a step quantile, no interpolation)."""

    def __init__(self, decay: float = 1.0, max_samples: int = 512) -> None:
        if not 0 < decay <= 1 or max_samples < 1:
            raise ValueError("decay must be in (0, 1] and max_samples at least 1")
        self.decay, self.buf = decay, deque(maxlen=max_samples)

    def add(self, x: float) -> None:
        self.buf.append(float(x))

    def __len__(self) -> int:
        return len(self.buf)

    def _weighted(self) -> list[tuple[float, float]]:
        n = len(self.buf)
        return [(v, self.decay ** (n - 1 - i)) for i, v in enumerate(self.buf)]

    def quantile(self, p: float) -> float | None:
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        if not self.buf:
            return None
        items = sorted(self._weighted())
        target = p * sum(w for _, w in items)
        acc = 0.0
        for v, w in items:
            acc += w
            if acc >= target - 1e-12:
                return v
        return items[-1][0]

    def mean(self) -> float | None:
        items = self._weighted()
        total = sum(w for _, w in items)
        return sum(v * w for v, w in items) / total if total else None


class ArmEstimate:
    def __init__(self, decay: float, max_samples: int) -> None:
        self.quality = DecayedBeta()
        self.latency = DecayedQuantiles(decay, max_samples)
        self.cost = DecayedQuantiles(decay, max_samples)


class BayesThompson(Policy):
    """Sample quality from each arm's decayed Beta posterior, subtract ``cost_weight`` times the decayed mean cost, take the best.
    Needs a ``LearningRouter`` (it reads ``router.est``). Propensities are a Monte Carlo estimate, seeded by the selection count."""

    name = "bayes_thompson"

    def __init__(self, draws: int = 200) -> None:
        self.draws = draws

    def _score(self, router: LearningRouter, a: str, rng: random.Random) -> float:
        e = router.est[a]
        c = e.cost.mean()
        return e.quality.sample(rng) - router.cost_weight * (0.0 if c is None else c)

    def choose(self, router: Router, candidates: list[str]) -> str:
        assert isinstance(router, LearningRouter)
        scores = {a: self._score(router, a, router.rng) for a in candidates}
        return max(candidates, key=lambda a: scores[a])

    def probabilities(self, router: Router, candidates: list[str]) -> dict[str, float]:
        assert isinstance(router, LearningRouter)
        rng, wins = random.Random(router.selections), dict.fromkeys(candidates, 0)
        for _ in range(self.draws):
            wins[max(candidates, key=lambda a: self._score(router, a, rng))] += 1
        return {a: n / self.draws for a, n in wins.items()}


class LearningRouter(Router):
    """A ``Router`` that also keeps per-arm decayed quality posteriors and cost/latency quantiles in ``est``. Its estimator
    state is in memory only (``to_dict`` does not carry it)."""

    def __init__(self, arms: Any, *, decay: float = 1.0, max_samples: int = 512, **kw: Any) -> None:
        kw.setdefault("policy", BayesThompson())
        super().__init__(arms, **kw)
        self.decay = decay
        self.est = {a: ArmEstimate(decay, max_samples) for a in self.arms}

    def update(self, arm: str, quality: float, cost: float = 0.0, *, latency: float | None = None, ok: bool = True, **kw: Any) -> float:
        reward = super().update(arm, quality, cost, latency=latency, ok=ok, **kw)
        if self.decay < 1.0:
            for e in self.est.values():
                e.quality.age(self.decay)
        e = self.est[arm]
        e.quality.add(min(max(quality if ok else 0.0, 0.0), 1.0))
        e.cost.add(cost)
        if latency is not None:
            e.latency.add(latency)
        return reward
