<div align="center">

![harsanyi, counterfactual DAG Shapley and pruning](./assets/banner.svg)

# harsanyi

**Counterfactual DAG Shapley credit assignment, 2nd-order Shapley-Taylor synergy/redundancy matrices, and deadweight subagent pruning.**

[![CI](https://github.com/david-engelmann/harsanyi/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/harsanyi/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](./crates/harsanyi-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/harsanyi/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](./LICENSE)

</div>

---

`harsanyi` credits each agent in a pipeline with its Shapley value computed only over sub-pipelines that can actually run, meaning every member's dependencies are also present, and then finds the runnable sub-pipeline with the highest value minus cost so you can drop the agents outside it.

## Run It

From a fresh clone, with a stable Rust toolchain:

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

The example is [`crates/harsanyi/examples/quickstart.rs`](./crates/harsanyi/examples/quickstart.rs). It builds a four-agent chain, supplies the observed value of each runnable prefix, and gets back the credit per agent and the pruning decision. The last agent adds 0.4 of value at a cost of 3.5, so it is pruned and net welfare rises.

### From Python

The crate is not on PyPI yet, so the Python module is built from the clone into a virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop --release --manifest-path crates/harsanyi-py/Cargo.toml
```

Then, with that environment active:

```sh
python examples/quickstart.py
```

Output:

```text
Shapley values: {'planner': 29.1, 'reranker': 12.1, 'retriever': 21.1, 'verbose_polisher': 0.1}
Pruned agents : ['verbose_polisher'] | Net welfare: 54.40 -> 57.50
```

[`examples/quickstart.py`](./examples/quickstart.py) runs the same four-agent chain through the bindings.

[`examples/monte_carlo.py`](./examples/monte_carlo.py) builds a planner with two overlapping retrievers and a formatter, trims a coalition with `effective_coalition`, and compares `estimate_shapley_mc` over 4,000 orderings with the exact values from `attribute_and_prune`.

```sh
python examples/monte_carlo.py
```

Output:

```text
effective coalition of [planner, formatter, retriever_b]: ['planner', 'retriever_b']
7 runnable coalitions observed
permutations evaluated: 4000
  planner      exact  21.333  estimate  21.346, standard error 0.047
  retriever_a  exact   5.333  estimate   5.295, standard error 0.046
  retriever_b  exact   3.333  estimate   3.298, standard error 0.042
  formatter    exact   2.000  estimate   2.061, standard error 0.031
```

## Scope

| In scope | Entry point |
| :--- | :--- |
| Exact Shapley values restricted to runnable (ancestor-closed) sub-pipelines, from one observed value per runnable sub-pipeline | `AttributionEngine::attribute_and_prune` |
| Pairwise synergy and redundancy scores, a core stability check and the best sub-pipeline by value minus cost | fields of `AttributionReport` |
| A cap on how many runnable sub-pipelines the exact path will enumerate, 50,000 by default | `AttributionEngine::with_max_ideals`, `count_ideals_up_to` |
| Sampled estimates with standard errors and 95% confidence intervals when the cap is exceeded, from a value function instead of a table | `estimate_shapley_owen`, `attribute_with_fallback` |
| Permutation sampling from an observation table | `estimate_shapley_mc` |
| Python bindings for the same API | `crates/harsanyi-py` |

| Out of scope | Notes |
| :--- | :--- |
| Running agents or measuring their output | You supply the observed values or a value function |
| Pipelines with cycles | The constructor returns an error |
| Pipelines with more than 63 agents | The constructor returns an error |
| Choosing which agents to add | Pruning only removes agents from the pipeline you describe |

## Related Repos

- [`vickrey`](https://github.com/david-engelmann/vickrey) runs procurement auctions and audit escrows for contracted work.
- [`chow`](https://github.com/david-engelmann/chow) routes work through inspection tiers and spot audits.
- [`deror`](https://github.com/david-engelmann/deror) allocates shared resources without money.
- [`pigou`](https://github.com/david-engelmann/pigou) prices congestion and admission for shared resources.

## Docs

- [docs/README.md](./docs/README.md) is the docs index.
- [docs/api.md](./docs/api.md) covers each public function, its inputs and its result fields.
- [docs/how-it-works.md](./docs/how-it-works.md) works the quickstart chain and an overlapping-retriever DAG by hand.
- [examples/README.md](./examples/README.md) lists the examples and what each one shows.
- [CHANGELOG.md](./CHANGELOG.md) lists changes by release.
- [CONTRIBUTING.md](./CONTRIBUTING.md) lists the local checks.
- [SECURITY.md](./SECURITY.md) covers reporting a vulnerability.

---

## Why `harsanyi` Exists

In sequential multi-agent pipelines (`Planner -> WebSearch + CloneSearch -> Synthesizer -> Critic + Polisher`), standard Shapley queries nonsensical broken coalitions (running `Critic` without `Planner`), while naive Leave-One-Out ablation simultaneously deletes *both* members of a redundant retriever pair because removing either one alone appears to lose zero value.

`harsanyi` restricts coalition games to **ancestor-closed order ideals** $\mathcal{D}(G)$, computes exact Harsanyi dividends $\Delta_v(C)$ via Möbius inversion, extracts **2nd-order Shapley-Taylor synergy/redundancy indices** $I_{ij}$, checks Core stability, and prunes deadweight bloat cleanly.

![harsanyi DAG attribution money shot](./assets/money-shot.svg)

---

## Live Terminal Session

![harsanyi benchmark terminal capture](./assets/demo.svg)

This image is the benchmark's real output. [`docs/demo/capture.py`](./docs/demo/capture.py) runs the command and draws what it prints, so the image can be refreshed after a change. With the virtual environment from the Python run above active, run

```sh
python docs/demo/capture.py --out assets/demo.svg --title "harsanyi DAG attribution benchmark" --shown-command "python benchmarks/bench_dag_attribution.py" -- python benchmarks/bench_dag_attribution.py
```

---

## Installation

The `harsanyi` crate and Python package are not published to crates.io or PyPI yet; install from GitHub.

### Rust (from git, zero Python dependencies)

```bash
cargo add harsanyi --git https://github.com/david-engelmann/harsanyi
```

### Python (build from a clone)

```bash
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/harsanyi-py/Cargo.toml
```

---

## Benchmark: 200 Eight-Agent DAG Workloads

Reproduce locally with `./.venv/bin/python benchmarks/bench_dag_attribution.py`:

```text
harsanyi 8-Agent DAG Attribution & Pruning Benchmark (200 workloads, 81 ideals/DAG)
Runtime: 158.20 ms
Wall time: 475.01 ms (incl. baselines & data generation)
------------------------------------------------------------------------------------
Method                      Avg Gross Val   Avg Agent Cost    Avg Net Welfare
------------------------------------------------------------------------------------
harsanyi (DAG + Harsanyi)          110.16            22.70              87.46
Unpruned Full 8-Agent DAG          110.65            40.00              70.65
Equal-Credit Cutoff                110.65            40.00              70.65
Leave-One-Out Ablation              69.45            17.20              52.25
------------------------------------------------------------------------------------
Execution cost reduced vs Full DAG: 43.25%
Wide 30-agent antichain (2^30 ideals): exact path refused by max_ideals guard; Owen fallback used 60000 oracle evaluations in 1110.4 ms, mean 95% CI half-width 0.127
```

<!-- bench-provenance:start -->
> **Library time:** median **158.20 ms** (IQR 136.16 to 197.26 ms) over 5 runs · wall time 663.20 ms · AMD EPYC 9D25 (shared VM) · rustc 1.91.1 · Python 3.12.3 · outcome lines verified identical across all runs · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

## Wide DAGs: the `max_ideals` Guard and Owen Fallback (0.4.0)

The exact lattice path is bounded by the number of order ideals,
not the number of agents: a 30-agent chain has 31 ideals and runs
exactly, while a 30-agent antichain has 2^30 and cannot be
enumerated at all. Every engine now carries a `max_ideals` cap
(default 50,000; `AttributionEngine::with_max_ideals` to change
it, `count_ideals_up_to` to probe a lattice saturatingly). Past
the cap, enumeration entry points fail with `TooManyIdeals`
instead of blowing up exponentially.

`attribute_with_fallback(value_fn, ...)` takes a value oracle
instead of an observation table and routes automatically: exact
attribution when the ideal count fits the cap, otherwise the
stratified Owen Monte Carlo estimator, which takes the diagonal
derivative of the lattice multilinear extension and samples it
through the interior extension so every oracle call lands on an
ideal. It returns per-agent estimates with standard errors and 95%
confidence intervals. On the benchmark's 30-agent antichain the
fallback prices all 30 agents from 60,000 oracle evaluations
with a mean CI half-width of 0.127.

[`examples/wide_dag_fallback.py`](./examples/wide_dag_fallback.py) counts ideals for a 30-agent chain and for 30 independent agents, then runs `attribute_with_fallback` on 8 independent agents under a cap of 100 ideals, with a value function whose Shapley values are known. With the virtual environment from [From Python](#from-python) active, run

```sh
python examples/wide_dag_fallback.py
```

Output:

```text
30-agent chain ideals: 31
30 independent agents ideals: more than 100,000
8 independent agents: 256 ideals, cap 100
Owen fallback, 16000 oracle evaluations
  a0: estimate 1.988, 95% CI [1.938, 2.038], true 2.000
  a1: estimate 2.996, 95% CI [2.944, 3.048], true 3.000
  a2: estimate 3.000, 95% CI [3.000, 3.000], true 3.000
```

---

## The Agent Economics Suite

Each library implements one mechanism for one decision an autonomous agent system makes repeatedly.

| Library | Mechanism |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Costly state verification, Bellman cascades, and spot-audit scheduling |
| [`wald`](https://github.com/david-engelmann/wald) | Anytime-valid betting e-processes, confidence sequences, and drift detectors |
| [`brierbook`](https://github.com/david-engelmann/brierbook) | Correlation-discounted judge markets, calibration reports, and Bayesian Truth Serum |
| [`kantor`](https://github.com/david-engelmann/kantor) | Shadow-priced, dependency-closed context compilation and submodular overlap discounting |
| [`deror`](https://github.com/david-engelmann/deror) | Non-monetary karma clearinghouse, matching, advance locks, and deadlock netting |
| [`pigou`](https://github.com/david-engelmann/pigou) | Multi-resource congestion tolls, per-tenant budget caps, and queue admission pricing |
| [`weitzman`](https://github.com/david-engelmann/weitzman) | Pandora's Box reservation prices, conjugate prior updates, and sequential search |
| **`harsanyi`** *(this repo)* | Counterfactual DAG Shapley credit attribution, Owen sampling, and step pruning |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Second-score procurement auctions, optimal reserve scores, VCG, and escrows |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Rational-inattention channel frontier compression and persuasion auditing |
| [`walras`](https://github.com/david-engelmann/walras) | Fisher, CES, and Arrow-Debreu general equilibrium clearing with KKT certificates |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmarks comparing each mechanism against strong baselines |

---
## License

MIT License. Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
