# harsanyi examples

Each Python example runs against the bindings built as in the README's [Python build](../README.md#python-build-from-a-clone). Run one with `python examples/<name>.py`.

| Example | What it shows |
| :--- | :--- |
| [quickstart.py](./quickstart.py) | Shapley values and pruning for a four-agent chain with `attribute_and_prune` |
| [monte_carlo.py](./monte_carlo.py) | `effective_coalition`, and `estimate_shapley_mc` with standard errors next to the exact values |
| [wide_dag_fallback.py](./wide_dag_fallback.py) | Ideal counts for a chain and for independent agents, and the Owen fallback checked against known Shapley values |

The Rust example is [crates/harsanyi/examples/quickstart.rs](../crates/harsanyi/examples/quickstart.rs). Run it with `cargo run -q -p harsanyi --example quickstart`.

[docs/how-it-works.md](../docs/how-it-works.md) works the quickstart chain and the `monte_carlo.py` DAG by hand.
