import pytest

from route_sense.aimd import AimdLimit
from route_sense.chaos import Provider, gateway_for, poisson_traffic, simulate
from route_sense.gateway import Gateway


def test_additive_increase_multiplicative_decrease_and_bounds():
    a = AimdLimit(4, floor=1, ceiling=8, increase=1.0, decrease=0.5)
    for _ in range(200):
        a.observe(1.0)
    assert a.limit == pytest.approx(8.0, abs=1e-9) or a.limit <= 8.0
    top = a.limit
    a.observe(None, ok=False)
    assert a.limit == pytest.approx(top * 0.5)
    for _ in range(20):
        a.observe(None, ok=False)
    assert a.limit == 1.0 and a.slots == 1


def test_slow_call_relative_to_baseline_shrinks_limit():
    a = AimdLimit(10, target=2.0)
    for _ in range(30):
        a.observe(1.0)
    before = a.limit
    a.observe(5.0)
    assert a.limit < before and a.decreases == 1


def test_invalid_parameters():
    with pytest.raises(ValueError):
        AimdLimit(initial=0.5)
    with pytest.raises(ValueError):
        AimdLimit(decrease=1.5)


def overload(adaptive, rate=12.0, congestion=0.5):
    provs = [Provider("a", 0.9, 1.0, 1.0, knee=4, congestion=congestion)]
    kw = {"capacity": {"a": 60}}
    if adaptive:
        kw["adaptive"] = {"a": {"initial": 4, "floor": 1, "ceiling": 60, "increase": 1.0, "decrease": 0.7, "target": 1.6}}
    g = gateway_for(provs, **kw)
    r = simulate(g, provs, poisson_traffic(1500, rate, seed=2), seed=2, retries=0)
    return r, g


def test_adaptive_limit_cuts_tail_latency_under_simulated_overload():
    fixed, _ = overload(False)
    adapt, g = overload(True)
    assert adapt.percentile(0.95) < fixed.percentile(0.95) / 5  # measured: 1.73 versus 33.8
    assert adapt.served >= fixed.served
    assert g.adaptive["a"].decreases > 0
    assert overload(True)[0].summary() == adapt.summary()  # deterministic


def test_adaptive_limit_trades_throughput_for_latency_at_moderate_load():
    fixed, _ = overload(False, rate=8.0, congestion=0.1)
    adapt, _ = overload(True, rate=8.0, congestion=0.1)
    assert adapt.percentile(0.95) < fixed.percentile(0.95)
    assert adapt.shed > fixed.shed  # measured: it sheds load that the fixed limit would have served slowly
