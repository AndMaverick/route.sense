# Evolution of route.sense

## 1. History

Baseline, from `git log`:

- `484a4ca` 2026-11-08 Add route_sense/__init__.py
- `4e20104` 2026-11-08 Add tests/__init__.py
- `3e6a51b` 2026-11-08 Add tests/test_route_sense.py
- `c231be0` 2026-11-08 Add README.md
- `a5eb8ed` 2026-11-08 Add LICENSE
- `08175a0` 2026-11-08 Add pyproject.toml
- `0361359` 2026-11-08 Add .gitignore
- `76a2224` 2026-11-08 Add .github/workflows/ci.yml
- `f6085bd` 2026-11-08 Update .github/workflows/ci.yml
- `0bbc30e` 2026-11-08 Update README.md
- `b6e1dac` 2026-11-08 Update pyproject.toml
- `892b523` 2026-11-19 route.sense 0.2.0: policies, floor routing, drift, breakers, budgets, segments, offline evaluation
- `643396d` 2026-11-20 README: remove hyphens from prose, tidy related links
- `9795d3b` 2026-11-20 Merge pull request #1 from AndMaverick/editorial-pass
- `e1cc2e8` 2026-11-20 README: a scene to open on, and links to the repositories that answer the next question
- `5526426` 2026-11-20 Merge pull request #2 from AndMaverick/editorial-voices

New work, local commits only:

- `985266c` Pareto routing and durable gateway.
- `dbf7255` Failure simulation, traffic replay, simulate CLI.
- `4ef90d8` Exports, commit-failure injection test, benchmark.
- `9da3659` Randomized recovery property test.
- `f02a069` Multi-seed configuration evaluation (`chaos.evaluate`).
- `d77a283` Estimators and Bayesian Thompson policy.
- `d4726eb` AIMD adaptive concurrency.
- `ec10871` Journal schema v2, upgrade, multi-process contention.
- README and documentation commits are in the log.

## 2. Defects and corrections

No genuine defects were found in the baseline code during this work. The only change to existing code is additive: `Router.select` and `Router.eligible` accept `exclude`, defaulting to empty. One defect class was caught in the new code before commit by a mutation check: if a commit fails after the in-memory router has advanced, memory and journal diverge. `Gateway._abort` rebuilds the router from the journal; `test_commit_failure_injection_keeps_memory_equal_to_disk` fails when that rebuild is removed (verified by disabling it).

Defects found in earlier work of this session while extending it: without catch-up, two processes sharing a journal would collide on the event sequence (primary key conflict) and diverge. This was found by reasoning before the multi-process test was written, not from a shipped failure; the fix is `Gateway._sync`, which applies other writers' events inside the write transaction, and creation now uses INSERT OR IGNORE then re-reads so two processes creating the same journal agree.

## 3. Architectural decisions and tradeoffs

- Journal events are inputs (a selection with its constraints, an outcome), not state. Recovery replays them through the same deterministic router, so no second serialization of router state is needed beyond the checkpoint. Cost: replay time grows until the next checkpoint.
- Capacity is enforced by passing the full arms as `exclude` to the router, so capacity, breakers, tags, cost and budget all compose in one eligibility path.
- Leases are not durable. A crash drops them, which frees slots; the alternative (durable leases with expiry) needs a clock and was left out.
- Pareto choice is separate from the bandit policies. It optimises a front rather than a scalar reward; the bandit learns, the Pareto layer chooses on the learned estimates.
- Simulation uses simulated time and a seeded generator only, so identical inputs give identical output.

## 4. Distinctive subsystems

- Pareto: `route_sense/pareto.py` (`pareto_front`, `front_ranks`, `hypervolume`, `ParetoRouter.choose`). Tests: `tests/test_pareto.py` (randomized front properties, exact hypervolume cases, constraints).
- Durable gateway: `route_sense/gateway.py` (`Gateway.route`, `complete`, `checkpoint`, `_recover`, `_abort`). Tests: `tests/test_gateway.py` (recovery equality, checkpoint compaction, capacity, 8 threads over 480 calls, SIGKILL of a child process three times, injected commit failures, 12 randomized operation sequences).
- Failure replay: `route_sense/chaos.py` (`simulate`, `Provider`, traffic JSONL). `evaluate` runs several gateway configurations over the same traffic and seeds. Tests: `tests/test_chaos.py` (repeatability, breaker versus no breaker, total outage reported, capacity shedding, malformed traffic).

- Estimators: `route_sense/estimators.py` (`DecayedBeta`, `DecayedQuantiles`, `LearningRouter`, `BayesThompson`). Tests: `tests/test_estimators.py` (closed-form Beta mean and variance with decay, brute-force quantile comparison over random streams, seeded regret comparison).
- Adaptive concurrency: `route_sense/aimd.py` (`AimdLimit`), `Gateway._limit`, `Provider.knee` and `congestion` in `chaos.py`. Tests: `tests/test_aimd.py`.
- Journal versioning and multi-process: `Gateway._upgrade`, `Gateway._sync`, `SCHEMA_VERSION`. Tests: `tests/test_journal_multiprocess.py` (real processes, one SIGKILLed, upgrade from a journal written by the code at commit `22bb20b` extracted with `git archive`, newer schema refused).

## 5. Unresolved challenges kept on purpose

- Capacity and AIMD limits are per process; processes share routing state but not leases.
- Estimator and AIMD state are not journaled, so they restart cold.
- Under the seeded drift test, plain discounting of the existing UCB1 router did worse than no discounting (97.7 versus 87.2); this is left as measured.
- Global lock around routing: throughput is bounded by one SQLite transaction per event.
- The simulator has no correlated failures or retry storms.
- The cost and latency optimism in `ParetoRouter.point` is a heuristic.

## 6. Reproduction

```
python -m pytest -q                                   # 80 passed
python -m coverage run --branch -m pytest -q && python -m coverage report --include='route_sense/*'   # 94 percent
PYTHONPATH=. python benchmarks/bench_gateway.py       # figures in STATUS.md
python -m route_sense simulate examples/providers.json --n 1000 --cost-weight 0.3
```

## 7. Possible evaluation and training uses

- Compare routing configurations on recorded traffic under scripted provider outages, with availability, cost and tail latency per run.
- Use `hypervolume` to score a routing policy's cost, quality and latency trade as one number.
- Generate logged routing decisions with propensities for off-policy estimators already in `offline.py`.
- Crash-recovery fixtures for testing serving code that keeps routing state.
