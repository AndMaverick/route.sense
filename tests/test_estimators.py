import math
import random

import pytest

from route_sense import Environment, Router, run
from route_sense.estimators import BayesThompson, DecayedBeta, DecayedQuantiles, LearningRouter


def test_beta_matches_closed_form_with_decay():
    rng, d = random.Random(3), 0.9
    xs = [float(rng.random() < 0.7) for _ in range(80)]
    est = DecayedBeta(2.0, 3.0)
    for x in xs:
        est.age(d)
        est.add(x)
    n = len(xs)
    a = sum(x * d ** (n - 1 - i) for i, x in enumerate(xs))
    b = sum((1 - x) * d ** (n - 1 - i) for i, x in enumerate(xs))
    assert est.mean == pytest.approx((2 + a) / (5 + a + b))
    s = 5 + a + b
    assert est.var == pytest.approx((2 + a) * (3 + b) / (s * s * (s + 1)))
    draws = [est.sample(random.Random(i)) for i in range(4000)]
    assert sum(draws) / len(draws) == pytest.approx(est.mean, abs=0.01)


def brute_quantile(values, decay, p, cap):
    vals = values[-cap:]
    n = len(vals)
    pairs = sorted((v, decay ** (n - 1 - i)) for i, v in enumerate(vals))
    total = sum(w for _, w in pairs)
    for k in range(len(pairs)):
        if sum(w for _, w in pairs[: k + 1]) >= p * total - 1e-12:
            return pairs[k][0]


def test_quantiles_match_brute_force_over_random_streams():
    rng = random.Random(5)
    for _ in range(40):
        decay, cap = rng.choice([1.0, 0.99, 0.9]), rng.choice([5, 50, 512])
        q, vals = DecayedQuantiles(decay, cap), []
        for _ in range(rng.randint(1, 120)):
            v = rng.random() * 10
            q.add(v)
            vals.append(v)
        for p in (0.0, 0.1, 0.5, 0.95, 1.0):
            assert q.quantile(p) == brute_quantile(vals, decay, p, cap)


def test_quantile_tracks_a_shift_that_a_plain_mean_misses():
    q = DecayedQuantiles(0.95)
    for _ in range(200):
        q.add(1.0)
    for _ in range(40):
        q.add(9.0)
    assert q.quantile(0.5) == 9.0
    plain = DecayedQuantiles(1.0)
    for v in [1.0] * 200 + [9.0] * 40:
        plain.add(v)
    assert plain.quantile(0.5) == 1.0
    assert DecayedQuantiles().quantile(0.5) is None
    with pytest.raises(ValueError):
        DecayedBeta().add(2.0)


def drift_env():
    def drift(t):
        return {"a": 0.9, "b": 0.6, "c": 0.5} if t < 400 else {"a": 0.4, "b": 0.6, "c": 0.5}
    return Environment({"a": 0.9, "b": 0.6, "c": 0.5}, {"a": 0.0, "b": 0.0, "c": 0.0}, drift=drift)


def mean_regret(make, seeds=range(1, 9), rounds=1000):
    return sum(run(make(s), drift_env(), rounds, seed=s).regret for s in seeds) / len(seeds)


def test_seeded_regret_comparison_under_drift():
    ucb_plain = mean_regret(lambda s: Router(["a", "b", "c"], seed=s))
    ucb_disc = mean_regret(lambda s: Router(["a", "b", "c"], seed=s, discount=0.98))
    bayes = mean_regret(lambda s: LearningRouter(["a", "b", "c"], seed=s, decay=0.98))
    print(f"mean regret: ucb {ucb_plain:.1f}, ucb discounted {ucb_disc:.1f}, bayes thompson decayed {bayes:.1f}")
    assert bayes < ucb_plain
    assert math.isfinite(ucb_disc)


def test_learning_router_deterministic_and_propensities_sum_to_one():
    def go():
        r = LearningRouter(["a", "b"], seed=4, decay=0.97, log=[])
        run(r, drift_env(), 100, seed=4)
        return r.pulls, r.est["a"].quality.mean
    assert go() == go()
    r = LearningRouter(["a", "b"], seed=1)
    run(r, drift_env(), 50, seed=1)
    p = BayesThompson().probabilities(r, ["a", "b"])
    assert sum(p.values()) == pytest.approx(1.0)
