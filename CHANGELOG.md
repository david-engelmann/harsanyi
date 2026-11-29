# Changelog

All notable changes to `harsanyi` are documented in this file.

## [Unreleased]

### Changed
- Renamed from `myerson` to `harsanyi` (David's ruling, 2026-11-28):
  the old PyPI name was taken by an unrelated package. Full rename of
  the repo, crates (`harsanyi`, `harsanyi-py`), Python package and
  module (`harsanyi._harsanyi`), and the public error type
  (`MyersonError` is now `HarsanyiError`). Scientific literature terms
  (the Myerson value, Myerson-DAG attribution, Harsanyi dividends) are
  unchanged. Binary snapshot magic bytes are unchanged, so
  `from_bytes` snapshots remain compatible.

## [0.1.0] - 2026-11-27

### Added
- Exact Myerson (1977) / Gilles–Owen–van den Brink conjunctive DAG Shapley solver (`AgentNode`, `CoalitionObservation`, `AttributionEngine`, `attribute_and_prune`) via Harsanyi dividend Möbius inversion over ancestor-closed order ideals $\mathcal{D}(G)$.
- Exact 2nd-order Shapley–Taylor pairwise synergy & redundancy matrix (`PairwiseInteraction`), Core stability excess (`max_core_excess`), and net-welfare-optimal ancestor-closed sub-pipeline pruner.
- Antithetic `SplitMix64` permutation Monte Carlo estimator (`estimate_shapley_mc`) with Welford standard errors + `pickle` snapshots.
