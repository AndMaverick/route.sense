"""Gateway throughput and failure-scenario benchmark. Run: python benchmarks/bench_gateway.py. Prints load average."""
import os
import tempfile
import time

from route_sense.chaos import Provider, gateway_for, poisson_traffic, simulate
from route_sense.gateway import Gateway


def throughput(sync: str, n: int = 3000) -> float:
    with tempfile.TemporaryDirectory() as d:
        g = Gateway(os.path.join(d, "b.db"), ["a", "b", "c"], synchronous=sync, checkpoint_every=1000)
        t = time.perf_counter()
        for _ in range(n):
            g.complete(g.route(), 1.0, 0.1, latency=0.2)
        rate = n / (time.perf_counter() - t)
        g.close()
        return rate


def recovery(n: int = 3000) -> tuple[float, int]:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.db")
        g = Gateway(p, ["a", "b", "c"], checkpoint_every=0)
        for _ in range(n):
            g.complete(g.route(), 1.0, 0.1)
        g.close()
        t = time.perf_counter()
        g2 = Gateway(p)
        return time.perf_counter() - t, g2.replayed


if __name__ == "__main__":
    print("load average (1m, 5m, 15m):", os.getloadavg())
    for sync in ("NORMAL", "FULL"):
        print(f"route+complete per second, synchronous={sync}: {throughput(sync):.0f}")
    secs, ev = recovery()
    print(f"recovery replaying {ev} journal events: {secs:.3f}s")
    provs = [Provider("cheap", 0.7, 0.2, 0.5, outages=((100.0, 300.0),)), Provider("mid", 0.85, 1.0, 1.0), Provider("big", 0.95, 4.0, 2.0)]
    traffic = poisson_traffic(1000, 2.0, seed=5)
    for trip in (0, 3):
        r = simulate(gateway_for(provs, trip_after=trip, cooldown=20, cost_weight=0.3), provs, traffic, seed=5)
        s = r.summary()
        print(f"outage scenario trip_after={trip}: availability {s['availability']} attempts {s['attempts']} cost {s['cost']} p95 {s['p95']} arms {s['by_arm']}")
