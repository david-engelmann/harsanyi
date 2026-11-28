# Changelog

All notable changes to `myerson` are documented in this file.

## [0.1.0] - 2026-11-27

### Added
- Exact Myerson (1977) / Gilles–Owen–van den Brink conjunctive DAG Shapley solver (`AgentNode`, `CoalitionObservation`, `AttributionEngine`, `attribute_and_prune`) via Harsanyi dividend Möbius inversion over ancestor-closed order ideals $\mathcal{D}(G)$.
- Exact 2nd-order Shapley–Taylor pairwise synergy & redundancy matrix (`PairwiseInteraction`), Core stability excess (`max_core_excess`), and net-welfare-optimal ancestor-closed sub-pipeline pruner.
- Antithetic `SplitMix64` permutation Monte Carlo estimator (`estimate_shapley_mc`) with Welford standard errors + `pickle` snapshots.
