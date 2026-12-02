"""Multi-objective routing: quality, cost and latency kept as separate objectives, with Pareto reasoning and hard constraints.

A scalar reward hides the trade. Here each arm is a point (quality up, cost down, latency down). ``front`` returns the
non-dominated arms. Because estimates are noisy, ``front(..., optimistic=True)`` ranks on the optimistic end of each
objective's interval, so an arm that might be on the front is not dropped before it has been measured.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .router import NoEligibleArm, Router
from .stats import hoeffding_radius

Point = tuple[float, float, float]  # (quality, cost, latency): maximise the first, minimise the others


def dominates(a: Point, b: Point) -> bool:
    """``a`` dominates ``b`` when it is no worse on every objective and strictly better on at least one."""
    no_worse = a[0] >= b[0] and a[1] <= b[1] and a[2] <= b[2]
    better = a[0] > b[0] or a[1] < b[1] or a[2] < b[2]
    return no_worse and better


def pareto_front(points: Mapping[str, Point]) -> list[str]:
    """Names of the non-dominated points, in input order. Identical points all survive (neither dominates the other)."""
    names = list(points)
    return [n for n in names if not any(dominates(points[m], points[n]) for m in names if m != n)]


def front_ranks(points: Mapping[str, Point]) -> dict[str, int]:
    """Non-dominated sorting: rank 0 is the front, rank 1 is the front once rank 0 is removed, and so on."""
    left, ranks, rank = dict(points), {}, 0
    while left:
        layer = pareto_front(left)
        for n in layer:
            ranks[n] = rank
            del left[n]
        rank += 1
    return ranks


def hypervolume(points: Iterable[Point], ref: Point) -> float:
    """Volume dominated by ``points`` and bounded by the reference point ``ref`` (worst acceptable quality, cost, latency).
    Exact, by slicing along quality. Points that do not beat ``ref`` on every objective contribute nothing."""
    pts = [(q, c, l) for q, c, l in points if q > ref[0] and c < ref[1] and l < ref[2]]
    if not pts:
        return 0.0
    pts.sort(key=lambda p: -p[0])
    total = 0.0
    for i, p in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else ref[0]
        layer = [(c, l) for _, c, l in pts[: i + 1]]
        total += (p[0] - nxt) * _area(layer, ref[1], ref[2])
    return total


def _area(layer: list[tuple[float, float]], rc: float, rl: float) -> float:
    layer = sorted(layer)
    area, best_l = 0.0, rl
    for i, (c, l) in enumerate(layer):
        best_l = min(best_l, l)
        nxt = layer[i + 1][0] if i + 1 < len(layer) else rc
        area += (nxt - c) * (rl - best_l)
    return area


@dataclass(frozen=True)
class Weights:
    """Relative importance of each objective for picking one arm off the front. Normalised on use."""

    quality: float = 1.0
    cost: float = 1.0
    latency: float = 1.0

    def __post_init__(self) -> None:
        if min(self.quality, self.cost, self.latency) < 0 or self.quality + self.cost + self.latency <= 0:
            raise ValueError("weights must be non-negative and not all zero")


@dataclass(frozen=True)
class Choice:
    arm: str
    front: tuple[str, ...]
    feasible: tuple[str, ...]
    scores: Mapping[str, float]


class ParetoRouter:
    """Chooses among a router's arms on the Pareto front of measured quality, cost and latency.

    Hard constraints (``min_quality``, ``max_cost``, ``max_latency``) are applied first on point estimates. Arms with no
    observations are tried first (cheapest hint first). The front is computed on optimistic intervals when
    ``optimistic`` is true, then one arm is picked by min-max normalised weighted distance to the ideal point.
    """

    def __init__(self, router: Router, *, delta: float = 0.05, optimistic: bool = True) -> None:
        self.router, self.delta, self.optimistic = router, delta, optimistic

    def point(self, arm: str) -> Point | None:
        r = self.router
        st = r.stats[arm]
        cost, lat = r.cost_estimate(arm), r.latency_estimate(arm)
        if st.quality.n == 0 or cost is None:
            return None
        lat = 0.0 if lat is None else lat
        q, c, l = st.quality.mean, cost, lat
        if self.optimistic:
            rad = hoeffding_radius(st.quality.n, self.delta)
            q = min(1.0, q + rad)
            scale = 1.0 / math.sqrt(st.quality.n)
            c, l = max(0.0, c * (1 - scale * 0.5)), max(0.0, l * (1 - scale * 0.5))
        return (q, c, l)

    def points(self, candidates: Iterable[str]) -> dict[str, Point]:
        return {a: p for a in candidates if (p := self.point(a)) is not None}

    def choose(self, weights: Weights = Weights(), *, min_quality: float | None = None, max_cost: float | None = None,
               max_latency: float | None = None, require: Iterable[str] = (), exclude: Iterable[str] = ()) -> Choice:
        r = self.router
        cands = r.eligible(require, max_cost, max_latency, exclude)
        if min_quality is not None:
            cands = [a for a in cands if r.stats[a].quality.n == 0 or r.stats[a].quality.mean >= min_quality]
        if not cands:
            raise NoEligibleArm("no arm satisfies the constraints")
        r.selections += 1
        fresh = [a for a in cands if self.point(a) is None]
        if fresh:
            pick = min(fresh, key=lambda a: (r.specs[a].cost_hint if r.specs[a].cost_hint is not None else math.inf, r.arms.index(a)))
            return Choice(pick, (), tuple(cands), {})
        pts = self.points(cands)
        front = pareto_front(pts)
        lo = [min(pts[a][i] for a in front) for i in range(3)]
        hi = [max(pts[a][i] for a in front) for i in range(3)]
        w = (weights.quality, weights.cost, weights.latency)
        wsum = sum(w)
        scores: dict[str, float] = {}
        for a in front:
            q, c, l = pts[a]
            gaps = [(hi[0] - q) / (hi[0] - lo[0]) if hi[0] > lo[0] else 0.0,
                    (c - lo[1]) / (hi[1] - lo[1]) if hi[1] > lo[1] else 0.0,
                    (l - lo[2]) / (hi[2] - lo[2]) if hi[2] > lo[2] else 0.0]
            scores[a] = sum(wi * g for wi, g in zip(w, gaps, strict=True)) / wsum
        pick = min(front, key=lambda a: (scores[a], r.arms.index(a)))
        return Choice(pick, tuple(front), tuple(cands), scores)
