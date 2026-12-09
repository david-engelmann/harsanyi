<div align="center">

![harsanyi, pipeline credit attribution and pruning](https://raw.githubusercontent.com/david-engelmann/harsanyi/main/assets/banner.svg)

# harsanyi

**Attribute credit and prune deadweight steps in multi-agent DAGs using Shapley values**

[![CI](https://github.com/david-engelmann/harsanyi/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/harsanyi/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/harsanyi?style=flat-square&color=F59E0B)](https://crates.io/crates/harsanyi)
[![docs.rs](https://img.shields.io/docsrs/harsanyi?style=flat-square)](https://docs.rs/harsanyi)
[![PyPI](https://img.shields.io/pypi/v/harsanyi?style=flat-square&color=3776AB)](https://pypi.org/project/harsanyi/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://github.com/david-engelmann/harsanyi/blob/main/crates/harsanyi-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](https://github.com/david-engelmann/harsanyi/blob/main/crates/harsanyi/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](https://github.com/david-engelmann/harsanyi/blob/main/LICENSE)

[**The Problem**](#the-problem) · [**Did It Work?**](#did-it-actually-work) · [**Quickstart**](#30-second-quickstart) · [**Docs**](#install--docs)

</div>

---

## The Problem

If a workflow has two similar web retrievers (`web_a` and `web_clone`) plus useless steps, naive **Leave-One-Out pruning** fails catastrophically: dropping only `web_a` hurts output by ~0 (since `web_clone` still runs), and dropping only `web_clone` hurts by ~0. Naive ablation scores both near zero and deletes **both**, wrecking pipeline quality!

`harsanyi` evaluates valid sub-pipelines along your dependency graph. It assigns fair credit across every agent, flags negative interactions (duplicates), keeps one good copy, and drops only redundant clones and no-ops.

## Did It Actually Work?

**Yes: cuts 43.25% of agent spend while keeping 99.6% of workflow quality (and matches `scalepan` exact Shapley within `2e-15`).**

![harsanyi pipeline cost and clone-safe pruning](https://raw.githubusercontent.com/david-engelmann/harsanyi/main/assets/money-shot.svg)

| Pruning Method (200 eight-agent DAGs) | Gross Quality | Agent Cost | Net Welfare (Quality - Cost) |
| :--- | :--- | :--- | :--- |
| **`harsanyi` (subset attribution)** | **110.16** | **22.70 (-43.3%)** | **87.46** |
| Unpruned Full 8-Agent DAG | 110.65 | 40.00 | 70.65 |
| Leave-One-Out Ablation | **69.45** *(drops both!)* | 17.20 | **52.25** |

**When it helps vs. when it does not:**
- **Confirmed in `scalepan` Q8:** Matches independent ground truth to `2e-15` across 200 test games while Leave-One-Out suffers MSE `6.62` on convex games.
- **Scaling limit & fallback:** Exact subset enumeration grows exponentially on wide un-chained graphs. When subsets exceed `max_ideals`, `harsanyi` refuses silent blowups and switches to seeded Owen Monte Carlo sampling (tested cleanly on 30-agent wide DAGs).

## 30-Second Quickstart

```sh
pip install harsanyi   # Python 3.9+ (prebuilt wheels)
cargo add harsanyi   # Rust
```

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

![harsanyi live terminal session](https://raw.githubusercontent.com/david-engelmann/harsanyi/main/assets/demo.svg)

</details>

## Install & Docs

**Rust** (`crates/harsanyi`):

```sh
cargo add harsanyi
```

Or in `Cargo.toml`:

```toml
[dependencies]
harsanyi = "0.4"
```

**Python 3.9+** (`crates/harsanyi-py`):

```sh
pip install harsanyi
```

Prebuilt wheels for Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x64`) are also attached to [GitHub Releases](https://github.com/david-engelmann/harsanyi/releases/latest). Or build from source:

```sh
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/harsanyi-py/Cargo.toml
```

**Documentation:**
- [How it works](https://github.com/david-engelmann/harsanyi/blob/main/docs/how-it-works.md): How valid sub-pipelines, duplicate detection, and Owen sampling work
- [API reference](https://github.com/david-engelmann/harsanyi/blob/main/docs/api.md): AgentNode, AttributionEngine, and OwenSampler APIs
- [Benchmark JSON](https://github.com/david-engelmann/harsanyi/blob/main/benchmarks/results/latest.json): 200-workload 8-agent DAG + 30-agent Owen fallback data

## The Agent Economics Suite

| Library | What it does |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Decide when to trust, verify, or block agent actions using tiered verification thresholds and spot audits |
| [`wald`](https://github.com/david-engelmann/wald) | Early stopping for AI evals and drift monitors using anytime-valid sequential e-processes |
| [`brierbook`](https://github.com/david-engelmann/brierbook) | Aggregate AI judge scores using Brier scoring, correlation discounting, and Bayesian Truth Serum |
| [`kantor`](https://github.com/david-engelmann/kantor) | Pack high-value chunks into an LLM context budget using shadow pricing, dependency closure, and deduplication |
| [`deror`](https://github.com/david-engelmann/deror) | Schedule shared locks across AI agents using karma credits, stable matching, and deadlock cycle netting |
| [`pigou`](https://github.com/david-engelmann/pigou) | Prevent 429 retry storms across AI agent fleets using priority admission and dynamic congestion pricing |
| [`weitzman`](https://github.com/david-engelmann/weitzman) | Order model and tool calls and stop early using Weitzman's Pandora's Box reservation prices |
| **`harsanyi`** *(this repo)* | Attribute credit and prune deadweight steps in multi-agent DAGs using Shapley values |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Pick the best agent bid and verify delivery using truthful VCG auctions and refundable deposits |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Compress agent telemetry and audit misleading summaries using rational inattention and Bayesian persuasion |
| [`walras`](https://github.com/david-engelmann/walras) | Allocate shared GPU, token, and review budgets across agent teams using Fisher market equilibrium |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmark suite comparing agent-economics libraries against strong simple baselines on shared random streams |

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](https://github.com/david-engelmann/harsanyi/blob/main/LICENSE).
