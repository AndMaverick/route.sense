# Status

All figures were produced by running the commands shown, on a shared 2 CPU container with other jobs running (load average about 2.0 at the final run, from `uptime`).

## Size

| | physical lines | non-blank lines |
|---|---|---|
| `route_sense/*.py` (git ls-files) | 1372 | 1139 |
| `tests/*.py` (git ls-files) | 780 | 632 |

New product modules this round: `pareto.py`, `gateway.py`, `chaos.py` (483 physical lines together), plus changes to `router.py` and `cli.py`.

## Tests

`python -m pytest -q`: 66 passed, 0 failed, 5.46 s. This includes the 57 original tests, unchanged. The slowest is the SIGKILL recovery test (about 2.1 s).

Coverage (`coverage run --branch -m pytest`, `route_sense/*`): 94 percent total. `gateway.py` 90, `chaos.py` 94, `pareto.py` 96, `cli.py` 90, `policies.py` 87.

## Benchmark (`PYTHONPATH=. python benchmarks/bench_gateway.py`, 1 minute load average 1.12 at start)

- Gateway route plus complete, file journal, `synchronous=NORMAL`: 17640 per second.
- Same with `synchronous=FULL`: 2039 per second.
- Recovery by replaying 6000 journal events with no checkpoint: 0.038 s.
- Outage scenario (1000 requests, one provider down for 200 simulated seconds, `cost_weight=0.3`): availability 0.982 with the breaker off, 0.999 with `trip_after=3`. One seed, one scenario: not a general claim.

## Not run

- No multi-process contention test (several processes sharing one journal). The gateway lock is per process.
- No power-loss test. SIGKILL of the process is tested; `synchronous=NORMAL` can lose the last transactions on power loss, `FULL` does not.
- No Python versions other than the one in the container.
- CI workflow not run here.

## Known limitations

- One process owns a journal at a time.
- Selection is journaled and replayed, so recovery cost is proportional to events since the last checkpoint (default every 500 outcomes).
- Pareto optimism uses a Hoeffding radius for quality and a heuristic shrink for cost and latency; it is a stated heuristic, not a proven bound.
- The failure simulator draws quality and failure independently, with no correlation between providers.
