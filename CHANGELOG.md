# Changelog

Entries correspond to real commits in this repository.

## Unreleased

- `985266c` Pareto multi-objective routing (`route_sense/pareto.py`) and the durable, capacity-aware `Gateway` (`route_sense/gateway.py`). `Router.select` and `Router.eligible` gained an optional `exclude` argument (backward compatible).
- `dbf7255` Deterministic provider failure simulation and traffic replay (`route_sense/chaos.py`), and the `simulate` CLI command.
- `4ef90d8` New APIs exported from the package, commit-failure injection test, `benchmarks/bench_gateway.py`.
- `9da3659` Randomized recovery property test.
- `f02a069` Multi-seed `evaluate` for comparing gateway configurations on recorded traffic.
- README serving section, STATUS and docs/EVOLUTION.
