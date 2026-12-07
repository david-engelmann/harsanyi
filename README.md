<div align="center">

![harsanyi, pipeline credit attribution and pruning](./assets/banner.svg)

# harsanyi

**Find out which agents or tool steps in a DAG workflow actually add value, keep one copy of duplicates, and delete the deadweight.**

[![CI](https://github.com/david-engelmann/harsanyi/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/harsanyi/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](./crates/harsanyi-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/harsanyi/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](./LICENSE)

[**The Problem**](#the-problem) · [**Did It Work?**](#did-it-actually-work) · [**Quickstart**](#30-second-quickstart) · [**Docs**](#install--docs)

</div>

---

## The Problem

If a workflow has two similar web retrievers (`web_a` and `web_clone`) plus useless steps, naive **Leave-One-Out pruning** fails catastrophically: dropping only `web_a` hurts output by ~0 (since `web_clone` still runs), and dropping only `web_clone` hurts by ~0. Naive ablation scores both near zero and deletes **both**, wrecking pipeline quality!

`harsanyi` evaluates valid sub-pipelines along your dependency graph. It assigns fair credit across every agent, flags negative interactions (duplicates), keeps one good copy, and drops only redundant clones and no-ops.

## Did It Actually Work?

**Yes: cuts 43.25% of agent spend while keeping 99.6% of workflow quality (and matches `scalepan` exact Shapley within `2e-15`).**

![harsanyi pipeline cost and clone-safe pruning](./assets/money-shot.svg)

| Pruning Method (200 eight-agent DAGs) | Gross Quality | Agent Cost | Net Welfare (Quality - Cost) |
| :--- | :--- | :--- | :--- |
| **`harsanyi` (subset attribution)** | **110.16** | **22.70 (-43.3%)** | **87.46** |
| Unpruned Full 8-Agent DAG | 110.65 | 40.00 | 70.65 |
| Leave-One-Out Ablation | **69.45** *(drops both!)* | 17.20 | **52.25** |

**When it helps vs. when it does not:**
- **Confirmed in `scalepan` Q8:** Matches independent ground truth to `2e-15` across 200 test games while Leave-One-Out suffers MSE `6.62` on convex games.
- **Scaling limit & fallback:** Exact subset enumeration grows exponentially on wide un-chained graphs. When subsets exceed `max_ideals`, `harsanyi` refuses silent blowups and switches to seeded Owen Monte Carlo sampling (tested cleanly on 30-agent wide DAGs).

## 30-Second Quickstart

**Rust:**

```sh
git clone https://github.com/david-engelmann/harsanyi
cd harsanyi
cargo run -q -p harsanyi --example quickstart
```

Output:

```text
Shapley values : {"planner": 29.1, "reranker": 12.1, "retriever": 21.1, "verbose_polisher": 0.09999999999999964}
Pruned agents  : ["verbose_polisher"]
Net welfare    : 54.40 -> 57.50
```

**Python:**

```python
import harsanyi

nodes = [
    harsanyi.AgentNode("plan", cost=1.0),
    harsanyi.AgentNode("ret_a", cost=3.0, dependencies=["plan"]),
    harsanyi.AgentNode("ret_b", cost=3.0, dependencies=["plan"]),
    harsanyi.AgentNode("noop", cost=2.0, dependencies=["ret_a"]),
]
engine = harsanyi.AttributionEngine(nodes)
obs = [
    harsanyi.CoalitionObservation([], 2.0),
    harsanyi.CoalitionObservation(["plan"], 12.0),
    harsanyi.CoalitionObservation(["plan", "ret_a"], 52.0),
    harsanyi.CoalitionObservation(["plan", "ret_b"], 52.0),
    harsanyi.CoalitionObservation(["plan", "ret_a", "ret_b"], 52.0),
    harsanyi.CoalitionObservation(["plan", "ret_a", "noop"], 52.0),
    harsanyi.CoalitionObservation(["plan", "ret_a", "ret_b", "noop"], 52.0),
]
rep = engine.attribute_and_prune(obs)
print(rep.optimal_coalition, rep.marginal_deadweight_ids)
```

<details>
<summary>Terminal session recording</summary>

![harsanyi live terminal session](./assets/demo.svg)

</details>

## Install & Docs

**Rust** (`crates/harsanyi`):

```toml
[dependencies]
harsanyi = { git = "https://github.com/david-engelmann/harsanyi" }
```

**Python 3.9+** (`crates/harsanyi-py`):

```sh
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/harsanyi-py/Cargo.toml
```

**Documentation:**
- [How it works](./docs/how-it-works.md): How valid sub-pipelines, duplicate detection, and Owen sampling work
- [API reference](./docs/api.md): AgentNode, AttributionEngine, and OwenSampler APIs
- [Benchmark JSON](./benchmarks/results/latest.json): 200-workload 8-agent DAG + 30-agent Owen fallback data

## The Agent Economics Suite

| Library | What it does |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Route each agent action to the cheapest check that pays for itself |
| [`wald`](https://github.com/david-engelmann/wald) | Stop eval runs early without inflating false alarms |
| [`brierbook`](https://github.com/david-engelmann/brierbook) | Combine multiple AI judges while down-weighting correlated clones |
| [`kantor`](https://github.com/david-engelmann/kantor) | Pack the highest-value context into a token budget while cutting duplicates and broken deps |
| [`deror`](https://github.com/david-engelmann/deror) | Share scarce locks across agents without starvation or circular deadlocks |
| [`pigou`](https://github.com/david-engelmann/pigou) | Prioritize high-value agent requests during traffic spikes to stop 429 retry storms |
| [`weitzman`](https://github.com/david-engelmann/weitzman) | Order expensive model/tool calls and stop once you have a good-enough answer |
| **`harsanyi`** *(this repo)* | Measure which workflow steps actually earn their cost and prune deadweight |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Pick subagent contractors using second-score auctions and anti-shirking escrows |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Compress noisy telemetry into compact signals and audit framing bias |
| [`walras`](https://github.com/david-engelmann/walras) | Balance shared GPU, context, and reviewer budgets across competing agent teams |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmark suite showing where each library beats simple baselines and where it does not |

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
