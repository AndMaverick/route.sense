import pytest

from route_sense.chaos import Provider, gateway_for, poisson_traffic, simulate, traffic_from_jsonl, traffic_to_jsonl

PROVS = [Provider("cheap", 0.7, 0.2, 0.5, outages=((50.0, 150.0),)), Provider("mid", 0.85, 1.0, 1.0), Provider("big", 0.95, 4.0, 2.0)]


def run(seed=3, **kw):
    g = gateway_for(PROVS, trip_after=3, cooldown=15, **kw)
    return simulate(g, PROVS, poisson_traffic(400, 2.0, seed=seed), seed=seed)


def test_repeatable_and_traffic_roundtrip():
    assert run().summary() == run().summary()
    tr = poisson_traffic(50, 3.0, seed=9)
    assert traffic_from_jsonl(traffic_to_jsonl(tr)) == tr


def test_breaker_protects_availability_during_outage():
    with_breaker = run().availability
    g = gateway_for(PROVS)  # no breaker
    without = simulate(g, PROVS, poisson_traffic(400, 2.0, seed=3), seed=3).availability
    assert with_breaker >= without
    assert with_breaker > 0.9


def test_total_outage_is_reported_not_hidden():
    provs = [Provider("only", outages=((0.0, 1e9),))]
    r = simulate(gateway_for(provs, trip_after=2, cooldown=5), provs, poisson_traffic(60, 1.0), seed=1)
    assert r.served == 0 and r.availability == 0.0 and r.failed + r.shed == 60


def test_capacity_sheds_load():
    provs = [Provider("a", latency=10.0)]
    r = simulate(gateway_for(provs, capacity={"a": 2}), provs, poisson_traffic(100, 5.0), seed=1, retries=0)
    assert r.shed > 0 and r.served + r.failed + r.shed == r.total


def test_bad_traffic_rejected():
    with pytest.raises(ValueError):
        traffic_from_jsonl('{"t": 5}\n{"t": 2}\n')
    with pytest.raises(ValueError):
        traffic_from_jsonl('{"t": "x"}\n')


def test_replay_state_is_durable(tmp_path):
    import json
    from route_sense.gateway import Gateway
    p = tmp_path / "c.db"
    g = gateway_for(PROVS, str(p), trip_after=3, cooldown=15)
    simulate(g, PROVS, poisson_traffic(150, 2.0, seed=4), seed=4)
    live = json.dumps(g.router.to_dict(), sort_keys=True)
    g.close()
    assert json.dumps(Gateway(p).router.to_dict(), sort_keys=True) == live


def test_cli_simulate(tmp_path, capsys):
    import json
    from route_sense.cli import main
    f = tmp_path / "p.json"
    f.write_text(json.dumps([{"name": "a", "quality": 0.9, "cost": 1.0}, {"name": "b", "outages": [[0, 5]]}]))
    assert main(["simulate", str(f), "--n", "50"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total"] == 50 and out["served"] + out["failed"] + out["shed"] == 50


def test_evaluate_ranks_breaker_above_no_breaker_and_is_deterministic():
    from route_sense.chaos import evaluate
    provs = [Provider("cheap", 0.7, 0.2, 0.5, outages=((100.0, 300.0),)), Provider("mid", 0.85, 1.0, 1.0), Provider("big", 0.95, 4.0, 2.0)]
    traffic = poisson_traffic(600, 2.0, seed=5)
    cfgs = {"no_breaker": {"cost_weight": 0.3}, "breaker": {"cost_weight": 0.3, "trip_after": 3, "cooldown": 20}}
    a = evaluate(cfgs, provs, traffic, seeds=(1, 2, 3))
    assert [s.as_dict() for s in a] == [s.as_dict() for s in evaluate(cfgs, provs, traffic, seeds=(1, 2, 3))]
    assert a[0].name == "breaker" and a[0].availability > a[1].availability
    assert all(s.runs == 3 for s in a)
