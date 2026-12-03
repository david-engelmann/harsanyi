# harsanyi examples

Each Python example runs against the bindings built as in the README's [Python build](../README.md#python-build-from-a-clone). Run one with `python examples/<name>.py`.

| Example | What it shows |
| :--- | :--- |
| [quickstart.py](./quickstart.py) | Shapley values and pruning for a four-agent chain with `attribute_and_prune` |
| [monte_carlo.py](./monte_carlo.py) | `effective_coalition`, and `estimate_shapley_mc` with standard errors next to the exact values |
| [wide_dag_fallback.py](./wide_dag_fallback.py) | Ideal counts for a chain and for independent agents, and the Owen fallback checked against known Shapley values |
| [redundant_retrievers.py](./redundant_retrievers.py) | Two retrievers that find the same evidence: credit, karma shares, pairwise interactions, pruning, the core check and a snapshot round trip |

The Rust example is [crates/harsanyi/examples/quickstart.rs](../crates/harsanyi/examples/quickstart.rs). Run it with `cargo run -q -p harsanyi --example quickstart`.

[docs/how-it-works.md](../docs/how-it-works.md) works the quickstart chain and the `monte_carlo.py` DAG by hand.

## Redundant retrievers

```sh
python examples/redundant_retrievers.py
```

Output:

```text
runnable sub-pipelines: 9
credit: {'doc_search': 5.3333, 'planner': 24.0, 'web_search': 5.3333, 'writer': 4.3333}
credit minus cost: {'doc_search': 2.3333, 'planner': 23.0, 'web_search': 0.8333, 'writer': 2.3333}
karma shares: {'doc_search': 0.1368, 'planner': 0.6154, 'web_search': 0.1368, 'writer': 0.1111}
interaction planner x doc_search: +16.0000
interaction planner x web_search: +16.0000
interaction web_search x doc_search: -6.6667
interaction planner x writer: +6.0000
interaction doc_search x writer: +1.3333
interaction web_search x writer: +1.3333
credit below cost: []
full pipeline: value 39.00  cost 10.50  net 28.50
best sub-pipeline ['planner', 'doc_search', 'writer']: value 35.00  cost 6.00  net 29.00  pruned ['web_search']
max core excess: 1.3333
snapshot and pickle give the same credit: True
```

Each retriever earns 5.3333 of credit, more than its cost, so neither shows up as credit below cost. The interaction between them is negative because each one is worth much less once the other has run. Dropping `web_search` raises the net value from 28.50 to 29.00, so `attribute_and_prune` prunes it. The core check finds that `planner`, `doc_search` and `writer` together earn 35.00 but are credited 24.0000 + 5.3333 + 4.3333 = 33.6667, an excess of 1.3333, so this split is not in the core.
