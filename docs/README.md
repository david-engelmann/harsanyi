# harsanyi docs

This folder documents the `harsanyi` crate and its Python bindings. Every page names the function in [`crates/harsanyi/src/lib.rs`](../crates/harsanyi/src/lib.rs) that does the work, so you can read the code behind each statement.

## Install

```sh
pip install harsanyi   # Python 3.9+ (prebuilt wheels)
cargo add harsanyi   # Rust
```

| Page | What it covers |
| :--- | :--- |
| [api.md](./api.md) | Each public type and function, its inputs, its result fields and the errors it returns |
| [how-it-works.md](./how-it-works.md) | Dividends, Shapley values and pruning worked by hand for the quickstart chain and the `monte_carlo.py` DAG, with a block that prints each result |
| [../examples/README.md](../examples/README.md) | An index of the examples |
| [../README.md](../README.md) | Plain-English overview, benchmark chart, quickstart, and suite links |
| [../crates/harsanyi/examples/quickstart.rs](../crates/harsanyi/examples/quickstart.rs) | The Rust example shown in the README |
| [../examples/quickstart.py](../examples/quickstart.py) | The same flow through the Python bindings |
| [../examples/monte_carlo.py](../examples/monte_carlo.py) | `effective_coalition`, and `estimate_shapley_mc` with standard errors next to the exact values |
| [../examples/wide_dag_fallback.py](../examples/wide_dag_fallback.py) | Ideal counts for a chain and for independent agents, and the Owen fallback checked against known Shapley values |
| [../examples/redundant_retrievers.py](../examples/redundant_retrievers.py) | Credit, interactions, pruning and the core check for two redundant retrievers, explained in [../examples/README.md](../examples/README.md#redundant-retrievers) |
| [../crates/harsanyi/tests/phase2_owen.rs](../crates/harsanyi/tests/phase2_owen.rs) | Tests for the `max_ideals` guard and the Owen estimator |
| [../benchmarks/bench_dag_attribution.py](../benchmarks/bench_dag_attribution.py) | The benchmark script, with recorded results in [../benchmarks/results/latest.json](../benchmarks/results/latest.json) |
| [demo/capture.py](./demo/capture.py) | Renders a real command's output to an SVG, used for [../assets/demo.svg](../assets/demo.svg) |
| [../CHANGELOG.md](../CHANGELOG.md) | Changes by release |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Local checks to run before a pull request |

Running `cargo doc --no-deps -p harsanyi --open` builds the API reference locally from the `///` comments in the source.

## How it works

1. **Runnable sub-pipelines.** You describe agents and their dependencies as a DAG. A set of agents can run only if every member's dependencies are in the set. These sets are the order ideals of the DAG. `feasible_coalitions` lists them and `effective_coalition` shrinks any set to the largest runnable part.
2. **Exact credit.** Given the observed value of every runnable sub-pipeline, `attribute_and_prune` computes each set's dividend by inclusion and exclusion over the runnable sets and splits each dividend equally among its members. That sum is each agent's Shapley value, and the values add up to the full pipeline's value minus the empty pipeline's value.
3. **Pruning.** The same call finds the runnable sub-pipeline with the highest value minus total cost and lists the agents outside it in `pruned_ids`.
4. **Large graphs.** The number of runnable sub-pipelines can grow exponentially with width. The engine counts them up to a cap first. Past the cap, `attribute_with_fallback` switches to a sampled estimate that only ever evaluates runnable sub-pipelines and reports confidence intervals.
