# Changelog

All notable changes to `harsanyi` are documented in this file.

## Unreleased

- Suite hygiene: added `deny.toml`, set crate `homepage` to `https://david-engelmann.github.io/scalepan/`, linked `cambist v1.0.0` + live WASM playground and the `scalepan` empirical report site, and decoupled `macos` from blocking GitHub Release creation in `release.yml`.

## [0.4.3] - 2026-12-10

### Changed
- Updated `README.md` (`Did It Actually Work`) and `assets/money-shot.svg` with strong-baseline `scalepan` v0.5 margins, multi-seed spreads, and honest verdicts.
- Removed the redundant `package.homepage` key from `crates/harsanyi/Cargo.toml` to eliminate the Cargo manifest warning.

## [Unreleased]

### Fixed
- `HarsanyiError::TooManyNodesForExact`: corrected the `Display` message from the stale 20-node constant to the enforced 63-node 64-bit mask cap.

### Changed
- Launch-readiness packaging & polish: `crates/harsanyi/LICENSE` for clean `.crate` archives, Python package `__version__`, live CI badge in `README.md`, automated GitHub Release artifact upload in `release.yml`, `wasm32`-safe `usize::try_from` length decoding in `from_bytes`.
- Upgraded `harsanyi-py` Python bindings from `pyo3 0.24` to `pyo3 0.30.1` (`abi3-py39`), added `docs/` API reference and index, refreshed `assets/demo.svg` via `docs/demo/capture.py`, switched README header to text-based `assets/banner.svg`, and cleaned former-name wording in the historical rename entry.


## [0.4.2] - 2026-12-09

### Documentation
- Added one-line `pip install harsanyi` and `cargo add harsanyi` install commands to the top of the `README.md` quickstart, `docs/README.md`, and `docs.rs` crate docs.

## [0.4.1] - 2026-12-08

### Fixed
- Switched relative `README.md` asset and documentation links to canonical GitHub URLs so images and links render on `crates.io` and PyPI.

### Changed
- Added `homepage` metadata to `crates/harsanyi/Cargo.toml` and updated `Cargo.lock` (`serde` / `serde_core` `1.0.230`).

## [0.4.0] - 2026-11-30

### Added
- Phase 2 upgrade (brief §5): `max_ideals` order-ideal count
  guard (`DEFAULT_MAX_IDEALS = 50_000`, `with_max_ideals`
  constructor, saturating `count_ideals_up_to`) replacing the
  old 20-node enumeration gate - the binding resource is the
  ideal count, so a 30-node chain (31 ideals) now runs exactly
  while a 30-node antichain (2^30 ideals) refuses fast with the
  new `TooManyIdeals` error. Automatic fallback:
  `estimate_shapley_owen` (stratified Owen Monte Carlo over the
  lattice multilinear extension, sampled through the interior
  extension `w(S) = v(largest ideal in S)` so every oracle call
  lands on an ideal) returns estimates with standard errors and
  95% CIs, and `attribute_with_fallback` routes between the
  exact solver and the estimator on the same cap, taking a
  value oracle instead of an exponential observation table.
  Oracles in `crates/harsanyi/tests/phase2_owen.rs`: capped
  counting vs enumeration on 40 random DAGs, guard separation
  of chain vs antichain at n = 30, Owen vs exact on 12 random
  games, fallback routing both ways (the wide branch checked
  against the symmetric truth `v(S) = |S|^2` on a 30-agent
  antichain), and 95% CI coverage across 60 seeds. One design
  correction is recorded: an ancestor-cone marginal form was
  implemented first and failed the exact-solver oracle on
  dependent DAGs; the interior-extension form replaced it and
  passes. Benchmark refreshed with a wide-antichain fallback
  leg (60,000 oracle evaluations, mean CI half-width 0.127).
  Test counts: **16 Rust** (1 unit + 15 integration),
  **13 Python**.
- Phase 1 correctness hardening (brief §5, gates G1-G4): brute-force
  permutation Shapley oracle vs the exact solver on 1,000 random DAG
  games (agreement to 1e-9), Shapley axiom checks (efficiency,
  additivity, symmetry, dummy) on random and constructed games, Monte
  Carlo CI coverage against exact values, and a 10,000-mutation
  `from_bytes` fuzz that must never panic. Test counts: **11 Rust**
  (1 unit + 10 integration in `crates/harsanyi/tests/phase1_oracles.rs`),
  **11 Python**.

### Changed
- Renamed to `harsanyi` (David's ruling, 2026-11-28):
  the old PyPI name was taken by an unrelated package. Full rename of
  the repo, crates (`harsanyi`, `harsanyi-py`), Python package and
  module (`harsanyi._harsanyi`), and the public error type
  (now `HarsanyiError`). Scientific literature terms
  (the Myerson value, Myerson-DAG attribution, Harsanyi dividends) are
  unchanged. Binary snapshot magic bytes are unchanged, so
  `from_bytes` snapshots remain compatible.

## [0.1.0] - 2026-11-27

### Added
- Exact Myerson (1977) / Gilles-Owen-van den Brink conjunctive DAG Shapley solver (`AgentNode`, `CoalitionObservation`, `AttributionEngine`, `attribute_and_prune`) via Harsanyi dividend Möbius inversion over ancestor-closed order ideals $\mathcal{D}(G)$.
- Exact 2nd-order Shapley-Taylor pairwise synergy & redundancy matrix (`PairwiseInteraction`), Core stability excess (`max_core_excess`), and net-welfare-optimal ancestor-closed sub-pipeline pruner.
- Antithetic `SplitMix64` permutation Monte Carlo estimator (`estimate_shapley_mc`) with Welford standard errors + `pickle` snapshots.
