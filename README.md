<div align="center">

![myerson — Counterfactual DAG Shapley & Pruning](./assets/banner.jpg)

# myerson

**Counterfactual DAG Shapley credit assignment, 2nd-order Shapley–Taylor synergy/redundancy matrices, and deadweight subagent pruning.**

[![Crates.io](https://img.shields.io/crates/v/myerson.svg?style=flat-square&logo=rust)](https://crates.io/crates/myerson)
[![PyPI](https://img.shields.io/pypi/v/myerson.svg?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/myerson/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/myerson/)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/myerson/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](./LICENSE)

</div>

---

## Why `myerson` Exists

In sequential multi-agent pipelines (`Planner -> WebSearch + CloneSearch -> Synthesizer -> Critic + Polisher`), standard Shapley queries nonsensical broken coalitions (running `Critic` without `Planner`), while naive Leave-One-Out ablation simultaneously deletes *both* members of a redundant retriever pair because removing either one alone appears to lose zero value.

Named after **Roger B. Myerson** (1977), `myerson` restricts coalition games to **ancestor-closed order ideals** $\mathcal{D}(G)$, computes exact Harsanyi dividends $\Delta_v(C)$ via Möbius inversion, extracts **2nd-order Shapley–Taylor synergy/redundancy indices** $I_{ij}$, checks Core stability, and prunes deadweight bloat cleanly.

![myerson DAG attribution money shot](./assets/money-shot.svg)

---

## Live Terminal Session

![myerson live terminal session](./assets/demo.svg)

---

## Benchmark: 200 Eight-Agent DAG Workloads

Reproduce locally with `./.venv/bin/python benchmarks/bench_dag_attribution.py`:

```text
myerson 8-Agent DAG Attribution & Pruning Benchmark (200 workloads, 81 ideals/DAG)
------------------------------------------------------------------------------------
Method                      Avg Gross Val   Avg Agent Cost    Avg Net Welfare
------------------------------------------------------------------------------------
myerson (DAG + Harsanyi)           110.16            22.70              87.46
Unpruned Full 8-Agent DAG          110.65            40.00              70.65
Equal-Credit Cutoff                110.65            40.00              70.65
Leave-One-Out Ablation              69.45            17.20              52.25
------------------------------------------------------------------------------------
Execution cost reduced vs Full DAG: 43.25%
```

<!-- bench-provenance:start -->
> **Library time:** median **49.97 ms** (IQR 46.37–89.26 ms) over 5 runs · wall time 278.30 ms · Apple M3 Max · rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew) · Python 3.12.7 · outcome lines verified identical across all runs · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

---

## The Agent Economics Suite

| Library | Mechanism | Production Problem Solved |
| :--- | :--- | :--- |
| [**`assize`**](https://github.com/david-engelmann/assize) | Costly State Verification & Bellman Cascades | Routes noisy inspection tiers & Stackelberg spot audits (`-75.0%` cost vs. static cutoff). |
| [**`ville`**](https://github.com/david-engelmann/ville) | Anytime-Valid Betting E-Processes & A/B | Sequential evals, drift detectors & `e-BH` FDR (`-63.6%` samples, valid $\alpha \le 5\%$). |
| [**`brierbook`**](https://github.com/david-engelmann/brierbook) | Cholesky Correlation LMSR & Truth Serum | Discounts correlated LLM judge clones + small-$N$ RBTS (`82.2%` vs. `63.0%` majority vote). |
| [**`kantor`**](https://github.com/david-engelmann/kantor) | Picard Min-Cut & Shadow-Price Context Compiler | Exact DAG ancestor closures with KV-cache & spam pricing (`100.3%` util @ `19.0%` cost). |
| [**`deror`**](https://github.com/david-engelmann/deror) | Karma Clearinghouse, Bundles & Cycle Netting | Non-monetary Gale-Shapley / Walrasian locks & deadlock swaps (`1.0 ep` p99, `0` lockouts). |
| [**`pigou`**](https://github.com/david-engelmann/pigou) | EIP-1559 Congestion Tolls & Naor Admission | Multi-resource token base-fees & queue tolls (`0` HTTP 429 storms, live `kantor` $\lambda_t$). |
| [**`weitzman`**](https://github.com/david-engelmann/weitzman) | Pandora's Box Optimal Sequential Search | Exact reservation-price Best-of-$N$ & DAG probing (`>55%` compute saved vs. fixed Best-of-$N$). |
| **`myerson`** *(this repo)* | Counterfactual DAG Shapley & Agent Pruning | Order-ideal Harsanyi attribution, synergy matrices & deadweight subagent pruning. |
| [**`vickrey`**](https://github.com/david-engelmann/vickrey) | Second-Score Auctions, VCG & Escrows | Multi-attribute subagent procurement & Holmström–Laffont anti-shirking bonds. |
| [**`kamenica`**](https://github.com/david-engelmann/kamenica) | Rational Inattention & Persuasion Auditing | Blahut–Arimoto telemetry compression & selective-disclosure sycophancy detection. |
| [**`walras`**](https://github.com/david-engelmann/walras) | Fisher DRF & Arrow–Debreu General Equilibrium | Multi-resource Eisenberg–Gale / Leontief DRF shadow prices & 11-crate full-stack clearing. |

---

## License

MIT License — Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
