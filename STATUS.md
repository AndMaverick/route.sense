# Status

All figures were produced by running the commands shown, on a shared 2 CPU container with other jobs running (load average 1.16 at the start of the final run, from `uptime`).

## Size

| | physical lines | non-blank lines |
|---|---|---|
| `route_sense/*.py` (git ls-files) | 1624 | 1344 |
| `tests/*.py` (git ls-files) | 1064 | 869 |

New product modules: `pareto.py`, `gateway.py`, `chaos.py`, `estimators.py`, `aimd.py`, plus changes to `router.py` and `cli.py`.

## Tests

`python -m pytest -q`: 80 passed, 0 failed, 13.89 s. This includes the 57 original tests, unchanged. The slowest are the seeded regret comparison (3.8 s) and the SIGKILL recovery test (3.2 s).

Coverage (`coverage run --branch -m pytest`, `route_sense/*`): 94 percent total. `gateway.py` 91, `chaos.py` 95, `pareto.py` 96, `estimators.py` 92, `aimd.py` 97, `cli.py` 90, `policies.py` 87.

## Benchmark (`PYTHONPATH=. python benchmarks/bench_gateway.py`, 1 minute load average 1.13 at start)

- Gateway route plus complete, file journal, `synchronous=NORMAL`: 16336 per second.
- Same with `synchronous=FULL`: 2136 per second.
- Recovery by replaying 6000 journal events with no checkpoint: 0.039 s.
- Outage scenario (1000 requests, one provider down for 200 simulated seconds, `cost_weight=0.3`): availability 0.982 with the breaker off, 0.999 with `trip_after=3`. One seed, one scenario: not a general claim.

- Seeded regret under drift (8 seeds, 1000 rounds, one arm degrades at round 400; `tests/test_estimators.py`): mean regret 87.2 for the existing UCB1 router, 97.7 for UCB1 with `discount=0.98`, 60.5 for the decayed Bayesian Thompson `LearningRouter`. One environment: not a general claim.
- Adaptive concurrency under a simulated overload (`tests/test_aimd.py`): p95 latency 33.8 with a fixed limit of 60 versus 1.73 with AIMD, 340 versus 319 requests served. At moderate load AIMD sheds more requests (769 versus 0) for lower latency (p95 1.40 versus 4.47).
- Multi-process: three worker processes plus one SIGKILLed worker on one journal; the sequence has no gaps or duplicates, `PRAGMA integrity_check` is ok, and replay equals live state.

## Not run

- No power-loss test. SIGKILL of the process is tested; `synchronous=NORMAL` can lose the last transactions on power loss, `FULL` does not.
- No Python versions other than the one in the container.
- CI workflow not run here.

## Known limitations

- Several processes can share a journal and catch up on each other's events, but in-flight leases and AIMD limits are per process, so capacity limits are not enforced across processes.
- `LearningRouter` estimator state and AIMD limits are in memory only and are not journaled.
- The multi-process test is a few hundred operations on one machine, not a stress test.
- Selection is journaled and replayed, so recovery cost is proportional to events since the last checkpoint (default every 500 outcomes).
- Pareto optimism uses a Hoeffding radius for quality and a heuristic shrink for cost and latency; it is a stated heuristic, not a proven bound.
- The failure simulator draws quality and failure independently, with no correlation between providers.
