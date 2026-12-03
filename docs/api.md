# harsanyi API reference

All items live in [`crates/harsanyi/src/lib.rs`](../crates/harsanyi/src/lib.rs). Every fallible call returns `Result<_, HarsanyiError>`, and the Python bindings raise `ValueError` with the same message. Python names match the Rust ones, and the defaults below are the Python keyword defaults from [`__init__.pyi`](../crates/harsanyi-py/python/harsanyi/__init__.pyi).

## Building a pipeline

### `AgentNode::new(id, cost, dependencies)`

One agent. `id` must be non-empty, `cost` finite and `>= 0`, and `dependencies` lists the ids it needs. Python defaults are `cost=0.0`, `dependencies=None`.

### `AttributionEngine::new(nodes)` and `AttributionEngine::with_max_ideals(nodes, max_ideals)`

Validates the DAG. Errors cover an empty list, more than 63 nodes, duplicate ids, unknown dependencies and cycles. `new` uses `DEFAULT_MAX_IDEALS` (50,000) as the cap on runnable sub-pipelines for the exact path, and `with_max_ideals` sets your own. `max_ideals()` returns the cap.

### Inspecting the DAG

- `count_ideals_up_to(cap)` returns the exact number of runnable sub-pipelines when it is at most `cap`, and `cap + 1` otherwise. It stops early, so it is cheap on wide graphs.
- `feasible_coalitions()` lists every runnable sub-pipeline. It fails with `TooManyIdeals` past the cap.
- `effective_coalition(coalition)` returns the largest runnable subset of any set of ids.
- `nodes()`, `to_bytes()` and `from_bytes(bytes)` read and serialize the configuration. Python also supports pickling.

## Exact attribution

### `CoalitionObservation::new(members, value)`

The observed value of one runnable sub-pipeline. `value` must be finite.

### `attribute_and_prune(&observations)`

Needs exactly one observation for every runnable sub-pipeline, including the empty one. A missing, duplicate or non-runnable observation, or an unknown agent id, is an error. Returns an `AttributionReport` with

| Field | Meaning |
| :--- | :--- |
| `shapley_values` | Credit per agent, summing to the full value minus the empty value |
| `net_contributions` | Credit minus the agent's cost |
| `karma_shares` | Positive credit normalized to sum to 1 |
| `interactions` | Pairwise `PairwiseInteraction { agent_a, agent_b, interaction }`, positive for synergy and negative for redundancy, sorted by size |
| `marginal_deadweight_ids` | Agents whose credit is below their cost |
| `optimal_coalition`, `pruned_ids` | The runnable sub-pipeline with the highest value minus cost, and the agents outside it |
| `full_gross_value`, `full_total_cost`, `full_net_welfare` | Value, cost and value minus cost of the full pipeline |
| `optimal_gross_value`, `optimal_total_cost`, `optimal_net_welfare` | The same for the optimal sub-pipeline |
| `max_core_excess` | Largest amount any runnable sub-pipeline earns beyond the credit given to its members. Zero or below means the credit split is in the core |

## Sampled attribution

### `estimate_shapley_mc(&observations, num_permutations, seed)`

Antithetic permutation sampling over the same observation table. Returns a `MonteCarloReport` with `shapley_estimates`, `standard_errors`, `net_contributions` and `permutations_evaluated`. Python defaults are `num_permutations=2000`, `seed=42`.

### `estimate_shapley_owen(value, strata, samples_per_stratum, seed)`

Takes a value function over runnable sub-pipelines instead of a table, so it works when there are too many to list. Requires `strata >= 1` and `samples_per_stratum >= 2`. Returns an `OwenReport` with `shapley_estimates`, `standard_errors`, `ci95_lower`, `ci95_upper`, `net_contributions`, `strata`, `samples_per_stratum` and `oracle_evaluations`. Python defaults are `strata=25`, `samples_per_stratum=40`, `seed=42`.

### `attribute_with_fallback(value, strata, samples_per_stratum, seed)`

If the number of runnable sub-pipelines is within the engine's cap, it evaluates the value function on each one and returns `AttributionOutcome::Exact(AttributionReport)`. Otherwise it returns `AttributionOutcome::Estimated(OwenReport)`. In Python the result is an `AttributionReport` or an `OwenReport`.

## Errors

`HarsanyiError` has one variant per failure, each with a message naming the bad input. See the `#[error(...)]` attributes near the top of [`lib.rs`](../crates/harsanyi/src/lib.rs) for the full list.
