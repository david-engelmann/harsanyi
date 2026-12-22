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

**Verdict: Tie on execution net welfare vs prune-once-and-reuse (`87.67` vs `87.67`, `+0.00`, `00000`), and Loss when counting the `81`-subset per-workload profiling cost (`-40.30` amortized penalty, `-----`). Role: reference / teaching implementation of DAG Shapley attribution.**

![harsanyi vs prune-once and exhaustive subset search](https://raw.githubusercontent.com/david-engelmann/harsanyi/main/assets/money-shot.svg)

In the pre-registered [`scalepan` v0.5 audit](https://github.com/david-engelmann/scalepan/blob/main/docs/results.md) (5 seeds x 200 8-node DAG workloads, `81` feasible subsets per DAG):

| Method (200 eight-agent DAGs, 5 seeds) | Execution Net Welfare | Subset Runs / Workload | Net w/ `0.5`/Run Profiling Cost | Verdict vs `harsanyi` |
| :--- | :--- | :--- | :--- | :--- |
| **Prune once on workload 0, then reuse** *(strongest)* | **87.67** | **81 once (`0.405`/avg)** | **87.47** | **Tie** (exec) / **Wins +40.30** (w/ cost) |
| Exhaustive best subset (per workload) | 87.67 | 81 / workload | 47.17 | Same exact execution optimum |
| **`harsanyi` (per-workload Shapley + prune)** | **87.67** | **81 / workload** | **47.17** (`-40.30`, `-----`) | **Tie** (exec) / **Loss** (profiling cost) |
| Unpruned Full 8-Agent DAG | 70.85 | 1 / workload | 70.35 | Worse (`-16.82` exec) |
| Leave-One-Out Ablation | 52.30 | 9 / workload | 47.80 | Drops both clones |

**Scenario assumptions & honest takeaways:**
- **When the topology repeats:** Because the optimal subgraph (`planner`, `web_a`, `code_search`, `synthesizer`, `critic`) stays identical across workloads, profiling once (`prune_once_reuse`) captures the full `87.67` welfare without paying `81` subset evaluations 200 times (`+0.0000`, `00000`).
- **When to use it:** `harsanyi` gives exact Shapley credit decomposition (agreeing with `scalepan` within `2e-15` in Q8) and Owen sampling when you specifically need per-agent fairness/credit attribution or diagnostic duplicate detection, not just one-time dead-node pruning.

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
| [`cambist`](https://github.com/david-engelmann/cambist) | Unified v1.0.0 umbrella crate (`cargo add cambist`, `pip install cambist`), 6-stage `ClearingFloor`, and [live WASM playground](https://david-engelmann.github.io/cambist/) |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmark suite and [static empirical report site](https://david-engelmann.github.io/scalepan/) comparing agent-economics libraries against strong simple baselines on shared random streams |

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](https://github.com/david-engelmann/harsanyi/blob/main/LICENSE).
