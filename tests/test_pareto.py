import random

import pytest

from route_sense import ArmSpec, NoEligibleArm, Router
from route_sense.pareto import ParetoRouter, Weights, dominates, front_ranks, hypervolume, pareto_front


def test_dominance_basic():
    assert dominates((1, 1, 1), (0.5, 2, 2))
    assert not dominates((1, 1, 1), (1, 1, 1))
    assert not dominates((1, 3, 1), (0.5, 2, 2))


def test_front_properties_random():
    rng = random.Random(7)
    for _ in range(200):
        pts = {f"a{i}": (rng.random(), rng.random(), rng.random()) for i in range(rng.randint(1, 12))}
        front = pareto_front(pts)
        assert front
        for n in front:
            assert not any(dominates(pts[m], pts[n]) for m in pts)
        for n in set(pts) - set(front):
            assert any(dominates(pts[m], pts[n]) for m in front)  # every dominated point is dominated by a front point
        ranks = front_ranks(pts)
        assert {n for n, r in ranks.items() if r == 0} == set(front)


def test_hypervolume_exact_cases_and_monotone():
    ref = (0.0, 2.0, 2.0)
    assert hypervolume([(0.9, 1, 1)], ref) == pytest.approx(0.9)
    two = hypervolume([(1.0, 1, 1.5), (0.5, 0.5, 1)], ref)
    # union by inclusion-exclusion: 1*1*0.5 + 0.5*1.5*1 - overlap (0.5*1*0.5)
    assert two == pytest.approx(0.5 + 0.75 - 0.25)
    assert hypervolume([(1.0, 1, 1.5), (0.5, 0.5, 1), (0.1, 1.9, 1.9)], ref) >= two
    assert hypervolume([(1.0, 3, 1)], ref) == 0.0


def _trained(optimistic=False):
    r = Router([ArmSpec("cheap", cost_hint=0.1), ArmSpec("mid", cost_hint=1), ArmSpec("big", cost_hint=5), ArmSpec("bad", cost_hint=6)])
    data = {"cheap": (0.6, 0.1, 0.2), "mid": (0.8, 1.0, 0.5), "big": (0.95, 5.0, 1.0), "bad": (0.5, 6.0, 2.0)}
    for a, (q, c, l) in data.items():
        for i in range(400):
            r.update(a, 1.0 if i % 100 < q * 100 else 0.0, c, latency=l)
    return ParetoRouter(r, optimistic=optimistic)


def test_dominated_arm_never_chosen_and_weights_move_choice():
    p = _trained()
    c = p.choose(Weights(1, 0, 0))
    assert "bad" not in c.front and c.arm == "big"
    assert p.choose(Weights(0, 1, 0)).arm == "cheap"
    assert p.choose(Weights(0, 0, 1)).arm == "cheap"


def test_constraints_and_infeasible():
    p = _trained()
    assert p.choose(Weights(1, 0, 0), max_cost=2.0).arm == "mid"
    assert p.choose(Weights(0, 1, 0), min_quality=0.75).arm == "mid"
    assert p.choose(Weights(), exclude=["cheap", "mid", "big"]).arm == "bad"
    with pytest.raises(NoEligibleArm):
        p.choose(Weights(), max_cost=0.01)


def test_unmeasured_arms_are_tried_cheapest_hint_first():
    r = Router([ArmSpec("x", cost_hint=3), ArmSpec("y", cost_hint=1)])
    assert ParetoRouter(r).choose().arm == "y"


def test_bad_weights():
    with pytest.raises(ValueError):
        Weights(0, 0, 0)
