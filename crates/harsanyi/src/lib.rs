#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! Counterfactual DAG Shapley credit assignment (Myerson 1977 / Gilles–Owen–van den Brink
//! conjunctive permission games), exact Harsanyi dividend Möbius inversion on ancestor-closed
//! coalitions, 2nd-order Shapley–Taylor synergy/redundancy matrices, and deadweight agent pruning.
//!
//! # Install
//!
//! ```sh
//! cargo add harsanyi
//! ```
//!
//! Python bindings are available via `pip install harsanyi` (`import harsanyi`).
//!
//! # Quickstart
//!
//! ```rust
//! use harsanyi::{AgentNode, AttributionEngine, CoalitionObservation};
//!
//! let nodes = vec![
//!     AgentNode::new("planner", 1.0, vec![]).unwrap(),
//!     AgentNode::new("retriever_a", 2.5, vec!["planner".into()]).unwrap(),
//!     AgentNode::new("retriever_clone", 2.5, vec!["planner".into()]).unwrap(),
//!     AgentNode::new("formatter_noop", 1.8, vec!["retriever_a".into()]).unwrap(),
//! ];
//! let engine = AttributionEngine::new(nodes).unwrap();
//! let obs = vec![
//!     CoalitionObservation::new(vec![], 0.0).unwrap(),
//!     CoalitionObservation::new(vec!["planner".into()], 10.0).unwrap(),
//!     CoalitionObservation::new(vec!["planner".into(), "retriever_a".into()], 50.0).unwrap(),
//!     CoalitionObservation::new(vec!["planner".into(), "retriever_clone".into()], 50.0).unwrap(),
//!     CoalitionObservation::new(
//!         vec!["planner".into(), "retriever_a".into(), "retriever_clone".into()],
//!         51.0,
//!     ).unwrap(),
//!     CoalitionObservation::new(
//!         vec!["planner".into(), "retriever_a".into(), "formatter_noop".into()],
//!         50.0,
//!     ).unwrap(),
//!     CoalitionObservation::new(
//!         vec![
//!             "planner".into(),
//!             "retriever_a".into(),
//!             "retriever_clone".into(),
//!             "formatter_noop".into(),
//!         ],
//!         51.0,
//!     ).unwrap(),
//! ];
//! let report = engine.attribute_and_prune(&obs).unwrap();
//! assert_eq!(report.optimal_coalition, vec!["planner", "retriever_a"]);
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const SNAP_HARSANYI: &[u8; 4] = b"MY01";
const MAX_DAG_NODES: usize = 63;
const TIE_EPS: f64 = 1e-12;

/// Default cap on the number of order ideals the exact lattice
/// path will enumerate, count, and Möbius-invert. The binding
/// resource is the ideal count, not the node count: a 30-node
/// chain has 31 ideals and runs exactly, while a 20-node
/// antichain has 1,048,576 and must fall back to sampling.
/// Engines built with [`AttributionEngine::with_max_ideals`]
/// carry their own cap.
pub const DEFAULT_MAX_IDEALS: usize = 50_000;

fn default_max_ideals() -> usize {
    DEFAULT_MAX_IDEALS
}

/// Typed errors returned by `harsanyi` constructors, attribution solvers, and pruners.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum HarsanyiError {
    /// The pipeline has no agent nodes.
    #[error("pipeline requires at least one agent node")]
    EmptyNodes,
    /// The pipeline has more than 63 nodes, the most a 64-bit coalition mask can hold. Holds the node count.
    #[error(
        "pipeline DAG supports at most {MAX_DAG_NODES} nodes for 64-bit coalition masks (got {0})"
    )]
    TooManyNodesForExact(usize),
    /// An agent node id is empty or only whitespace.
    #[error("agent node id must be non-empty")]
    EmptyNodeId,
    /// Two agent nodes share this id.
    #[error("duplicate agent node id: '{0}'")]
    DuplicateNodeId(String),
    /// This id does not name a node in the pipeline.
    #[error("unknown agent node id: '{0}'")]
    UnknownNodeId(String),
    /// Node `node` lists a dependency `dep` that is not a node in the pipeline.
    #[error("unknown dependency '{dep}' on node '{node}'")]
    UnknownDependency {
        /// Dependent node id.
        node: String,
        /// Missing dependency id.
        dep: String,
    },
    /// The dependency graph has a cycle. Holds the id of a node on it.
    #[error("pipeline dependency graph contains a cycle involving '{0}'")]
    CyclicGraph(String),
    /// Node `id` has a cost `value` that is negative, NaN or infinite.
    #[error("invalid cost for node '{id}': {value} (must be finite and >= 0)")]
    InvalidCost {
        /// Node id.
        id: String,
        /// Cost value given.
        value: f64,
    },
    /// A coalition observation has a value that is NaN or infinite.
    #[error("invalid coalition value: {0} (must be finite)")]
    InvalidCoalitionValue(f64),
    /// An observed coalition includes an agent but not all of that agent's dependencies, so it cannot run. Holds its members.
    #[error("coalition {0:?} is not ancestor-closed under DAG dependencies")]
    CoalitionNotAncestorClosed(Vec<String>),
    /// The same coalition was observed more than once. Holds its members.
    #[error("duplicate coalition observation for {0:?}")]
    DuplicateCoalitionObservation(Vec<String>),
    /// No observation was given for this runnable coalition. Exact attribution needs a value for every one. Holds its members.
    #[error("missing feasible ancestor-closed coalition observation for {0:?}")]
    MissingCoalitionObservation(Vec<String>),
    /// `num_permutations` was 0. Holds the value given.
    #[error("num_permutations must be >= 1 (got {0})")]
    InvalidPermutationCount(usize),
    /// The DAG has more order ideals than the engine's `max_ideals` cap (`limit`), so the exact lattice path refuses to enumerate them.
    #[error("order-ideal count exceeds the engine's max_ideals cap of {limit}; raise the cap or use the Owen Monte Carlo fallback")]
    TooManyIdeals {
        /// Configured order-ideal cap.
        limit: usize,
    },
    /// The Owen estimator needs `strata >= 1` and `samples_per_stratum >= 2`.
    #[error("Owen estimator requires strata >= 1 and samples_per_stratum >= 2 (got strata={strata}, samples_per_stratum={samples_per_stratum})")]
    InvalidOwenParams {
        /// Number of strata requested.
        strata: usize,
        /// Samples per stratum requested.
        samples_per_stratum: usize,
    },
    /// A binary snapshot passed to `from_bytes` could not be decoded. Holds the reason.
    #[error("corrupted binary state snapshot: {0}")]
    CorruptedSnapshot(&'static str),
}

#[derive(Debug, Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn total(self) -> f64 {
        self.sum + self.comp
    }
}

/// Agent or tool node in an execution pipeline DAG $G = (V, E)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentNode {
    /// Unique, non-empty node id.
    pub id: String,
    /// Cost of running this agent, finite and `>= 0`. Pruning weighs it against the value the agent adds.
    pub cost: f64,
    /// Ids of the nodes this agent needs. A coalition can include this agent only if it includes all of them.
    pub dependencies: Vec<String>,
}

impl AgentNode {
    /// Construct and validate an [`AgentNode`].
    pub fn new(
        id: impl Into<String>,
        cost: f64,
        dependencies: Vec<String>,
    ) -> Result<Self, HarsanyiError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(HarsanyiError::EmptyNodeId);
        }
        if !cost.is_finite() || cost < 0.0 {
            return Err(HarsanyiError::InvalidCost { id, value: cost });
        }
        Ok(Self {
            id,
            cost,
            dependencies,
        })
    }
}

/// Characteristic value $v(C)$ observed for an ancestor-closed sub-pipeline $C \in \mathcal{D}(G)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoalitionObservation {
    /// Ids of the agents in the coalition, in any order.
    pub members: Vec<String>,
    /// Observed value of running only these agents. Must be finite.
    pub value: f64,
}

impl CoalitionObservation {
    /// Construct a [`CoalitionObservation`], rejecting a value that is NaN or infinite.
    pub fn new(members: Vec<String>, value: f64) -> Result<Self, HarsanyiError> {
        if !value.is_finite() {
            return Err(HarsanyiError::InvalidCoalitionValue(value));
        }
        Ok(Self { members, value })
    }
}

/// Pairwise Shapley–Taylor 2nd-order interaction entry (`> 0` synergy, `< 0` redundancy).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseInteraction {
    /// First agent of the pair.
    pub agent_a: String,
    /// Second agent of the pair.
    pub agent_b: String,
    /// Second-order interaction value, positive when the pair is worth more together and negative when they overlap.
    pub interaction: f64,
}

/// Full Myerson-DAG attribution, synergy/redundancy decomposition, and deadweight pruning report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributionReport {
    /// Exact Myerson-DAG Shapley values $\phi_i(v^G)$ summing to $v(V) - v(\emptyset)$.
    pub shapley_values: BTreeMap<String, f64>,
    /// Cost-adjusted Shapley surplus $\phi_i(v^G) - c_i$.
    pub net_contributions: BTreeMap<String, f64>,
    /// Normalized positive budget/Karma share weights $\max(\phi_i, 0) / \sum_j \max(\phi_j, 0)$.
    pub karma_shares: BTreeMap<String, f64>,
    /// 2nd-order Shapley–Taylor interactions sorted by `|interaction|` descending.
    pub interactions: Vec<PairwiseInteraction>,
    /// Agents whose individual Shapley value fails to cover their execution cost ($\phi_i < c_i$).
    pub marginal_deadweight_ids: Vec<String>,
    /// Exact net-welfare-maximizing ancestor-closed sub-pipeline $C^* = \arg\max_C (v(C) - \sum_{i \in C} c_i)$.
    pub optimal_coalition: Vec<String>,
    /// Agents pruned when moving from full pipeline $V$ to $C^*$.
    pub pruned_ids: Vec<String>,
    /// Observed value of the full pipeline.
    pub full_gross_value: f64,
    /// Sum of every agent's cost.
    pub full_total_cost: f64,
    /// `full_gross_value` minus `full_total_cost`.
    pub full_net_welfare: f64,
    /// Observed value of `optimal_coalition`.
    pub optimal_gross_value: f64,
    /// Sum of the costs of the agents in `optimal_coalition`.
    pub optimal_total_cost: f64,
    /// `optimal_gross_value` minus `optimal_total_cost`, the highest value minus cost of any runnable sub-pipeline.
    pub optimal_net_welfare: f64,
    /// Maximum sub-coalitional blocking excess `max_{C in D(G)} ((v(C) - v(empty)) - sum_{i in C} phi_i)` (`<= 0` iff Shapley lies in the Core!).
    pub max_core_excess: f64,
}

/// Monte Carlo Shapley estimate with empirical standard errors from antithetic `SplitMix64` permutations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonteCarloReport {
    /// Estimated Shapley value per agent, the mean marginal contribution over sampled orderings that respect the DAG.
    pub shapley_estimates: BTreeMap<String, f64>,
    /// Standard error of each estimate, from the spread across antithetic pairs.
    pub standard_errors: BTreeMap<String, f64>,
    /// Each estimate minus the agent's cost.
    pub net_contributions: BTreeMap<String, f64>,
    /// Number of orderings sampled. Orderings come in antithetic pairs, so an odd request is rounded up by one.
    pub permutations_evaluated: usize,
}

/// DAG-restricted cooperative game attribution & deadweight pruning engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributionEngine {
    nodes: Vec<AgentNode>,
    node_index: BTreeMap<String, usize>,
    topo_order: Vec<usize>,
    /// Bitmask of strict + reflexive ancestors for each node `i` (when `n <= 63`).
    ancestor_masks: Vec<u64>,
    /// Cap on the order-ideal count for the exact lattice path;
    /// see [`DEFAULT_MAX_IDEALS`]. Not persisted in snapshots.
    #[serde(default = "default_max_ideals")]
    max_ideals: usize,
}

impl AttributionEngine {
    /// Construct and validate an [`AttributionEngine`] over a pipeline DAG,
    /// with the default exact-path ideal cap [`DEFAULT_MAX_IDEALS`].
    pub fn new(nodes: Vec<AgentNode>) -> Result<Self, HarsanyiError> {
        Self::build(nodes, DEFAULT_MAX_IDEALS)
    }

    /// Construct an engine with a custom exact-path ideal cap.
    /// The exact path refuses with [`HarsanyiError::TooManyIdeals`]
    /// once the DAG's order-ideal count exceeds `max_ideals`;
    /// [`Self::attribute_with_fallback`] switches to the Owen
    /// Monte Carlo estimator at the same threshold.
    pub fn with_max_ideals(
        nodes: Vec<AgentNode>,
        max_ideals: usize,
    ) -> Result<Self, HarsanyiError> {
        Self::build(nodes, max_ideals)
    }

    /// The engine's exact-path ideal cap.
    #[must_use]
    pub fn max_ideals(&self) -> usize {
        self.max_ideals
    }

    fn build(nodes: Vec<AgentNode>, max_ideals: usize) -> Result<Self, HarsanyiError> {
        if nodes.is_empty() {
            return Err(HarsanyiError::EmptyNodes);
        }
        if nodes.len() > MAX_DAG_NODES {
            return Err(HarsanyiError::TooManyNodesForExact(nodes.len()));
        }

        let mut node_index = BTreeMap::new();
        for (i, node) in nodes.iter().enumerate() {
            AgentNode::new(&node.id, node.cost, vec![])?;
            if node_index.insert(node.id.clone(), i).is_some() {
                return Err(HarsanyiError::DuplicateNodeId(node.id.clone()));
            }
        }

        let n = nodes.len();
        let mut deps_idx = vec![Vec::new(); n];
        for (i, node) in nodes.iter().enumerate() {
            for dep in &node.dependencies {
                let Some(&d) = node_index.get(dep) else {
                    return Err(HarsanyiError::UnknownDependency {
                        node: node.id.clone(),
                        dep: dep.clone(),
                    });
                };
                if d == i {
                    return Err(HarsanyiError::CyclicGraph(node.id.clone()));
                }
                if !deps_idx[i].contains(&d) {
                    deps_idx[i].push(d);
                }
            }
        }

        let mut color = vec![0u8; n];
        let mut topo_order = Vec::with_capacity(n);
        for u in 0..n {
            if color[u] == 0 {
                Self::dfs_topo(u, &deps_idx, &nodes, &mut color, &mut topo_order)?;
            }
        }

        let mut ancestor_masks = vec![0u64; n];
        for &u in &topo_order {
            let mut m = 1u64 << u;
            for &d in &deps_idx[u] {
                m |= ancestor_masks[d];
            }
            ancestor_masks[u] = m;
        }

        Ok(Self {
            nodes,
            node_index,
            topo_order,
            ancestor_masks,
            max_ideals,
        })
    }

    fn dfs_topo(
        u: usize,
        deps: &[Vec<usize>],
        nodes: &[AgentNode],
        color: &mut [u8],
        topo: &mut Vec<usize>,
    ) -> Result<(), HarsanyiError> {
        color[u] = 1;
        for &d in &deps[u] {
            if color[d] == 1 {
                return Err(HarsanyiError::CyclicGraph(nodes[u].id.clone()));
            }
            if color[d] == 0 {
                Self::dfs_topo(d, deps, nodes, color, topo)?;
            }
        }
        color[u] = 2;
        topo.push(u);
        Ok(())
    }

    /// The agent nodes this engine was built with.
    #[must_use]
    pub fn nodes(&self) -> &[AgentNode] {
        &self.nodes
    }

    #[inline]
    fn is_mask_closed(&self, mask: u64) -> bool {
        let mut m = mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            if (self.ancestor_masks[i] & mask) != self.ancestor_masks[i] {
                return false;
            }
            m &= m - 1;
        }
        true
    }

    /// Compute the maximal ancestor-closed executable subset $\sigma(S) \subseteq S$ for arbitrary $S$.
    pub fn effective_coalition(&self, coalition: &[String]) -> Result<Vec<String>, HarsanyiError> {
        let mut mask = 0u64;
        for id in coalition {
            let Some(&idx) = self.node_index.get(id) else {
                return Err(HarsanyiError::UnknownNodeId(id.clone()));
            };
            mask |= 1u64 << idx;
        }
        let eff_mask = self.effective_mask(mask);
        Ok(self.mask_to_ids(eff_mask))
    }

    #[inline]
    fn effective_mask(&self, mask: u64) -> u64 {
        let mut active = 0u64;
        for &u in &self.topo_order {
            let bit = 1u64 << u;
            if (mask & bit) != 0
                && (self.ancestor_masks[u] & !bit & active) == (self.ancestor_masks[u] & !bit)
            {
                active |= bit;
            }
        }
        active
    }

    fn mask_to_ids(&self, mask: u64) -> Vec<String> {
        let mut out = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                out.push(node.id.clone());
            }
        }
        out
    }

    /// Count the DAG's order ideals, saturating at `cap + 1`: the
    /// return value is the exact count when it is `<= cap`, and
    /// `cap + 1` (a strict lower bound) once the count exceeds the
    /// cap, at which point the traversal stops early. Counting
    /// visits only valid ideals, so the cost is proportional to
    /// `min(ideal count, cap)`, never to `2^n`.
    #[must_use]
    pub fn count_ideals_up_to(&self, cap: u64) -> u64 {
        let mut count = 0u64;
        self.count_backtrack(0, 0, cap, &mut count);
        count
    }

    fn count_backtrack(&self, pos: usize, current_mask: u64, cap: u64, count: &mut u64) {
        if *count > cap {
            return;
        }
        if pos == self.topo_order.len() {
            *count += 1;
            return;
        }
        let u = self.topo_order[pos];
        self.count_backtrack(pos + 1, current_mask, cap, count);
        let strict_anc = self.ancestor_masks[u] & !(1u64 << u);
        if (current_mask & strict_anc) == strict_anc {
            self.count_backtrack(pos + 1, current_mask | (1u64 << u), cap, count);
        }
    }

    /// Enumerate all ancestor-closed coalitions $\mathcal{D}(G)$ via backtracking over topological order
    /// (visits ONLY valid ideals without scanning $2^N$ infeasible subsets!).
    pub fn feasible_coalitions(&self) -> Result<Vec<Vec<String>>, HarsanyiError> {
        let masks = self.enumerate_closed_masks()?;
        Ok(masks.into_iter().map(|m| self.mask_to_ids(m)).collect())
    }

    fn enumerate_closed_masks(&self) -> Result<Vec<u64>, HarsanyiError> {
        if self.count_ideals_up_to(self.max_ideals as u64) > self.max_ideals as u64 {
            return Err(HarsanyiError::TooManyIdeals {
                limit: self.max_ideals,
            });
        }
        let mut ideals = Vec::new();
        self.backtrack_ideals(0, 0u64, &mut ideals);
        ideals.sort_by_key(|m| (m.count_ones(), *m));
        Ok(ideals)
    }

    fn backtrack_ideals(&self, pos: usize, current_mask: u64, out: &mut Vec<u64>) {
        if pos == self.topo_order.len() {
            out.push(current_mask);
            return;
        }
        let u = self.topo_order[pos];
        // Branch 1: exclude u
        self.backtrack_ideals(pos + 1, current_mask, out);
        // Branch 2: include u iff all strict ancestors of u are already in current_mask
        let strict_anc = self.ancestor_masks[u] & !(1u64 << u);
        if (current_mask & strict_anc) == strict_anc {
            self.backtrack_ideals(pos + 1, current_mask | (1u64 << u), out);
        }
    }

    fn parse_observations(
        &self,
        observations: &[CoalitionObservation],
        ideals: &[u64],
    ) -> Result<Vec<f64>, HarsanyiError> {
        let mut mask_to_pos = BTreeMap::new();
        for (pos, &m) in ideals.iter().enumerate() {
            mask_to_pos.insert(m, pos);
        }

        let mut values: Vec<Option<f64>> = vec![None; ideals.len()];
        for obs in observations {
            if !obs.value.is_finite() {
                return Err(HarsanyiError::InvalidCoalitionValue(obs.value));
            }
            let mut m = 0u64;
            for id in &obs.members {
                let Some(&idx) = self.node_index.get(id) else {
                    return Err(HarsanyiError::UnknownNodeId(id.clone()));
                };
                m |= 1u64 << idx;
            }
            if !self.is_mask_closed(m) {
                return Err(HarsanyiError::CoalitionNotAncestorClosed(
                    obs.members.clone(),
                ));
            }
            let pos = mask_to_pos[&m];
            if values[pos].is_some() {
                return Err(HarsanyiError::DuplicateCoalitionObservation(
                    self.mask_to_ids(m),
                ));
            }
            values[pos] = Some(obs.value);
        }

        let mut out = Vec::with_capacity(ideals.len());
        for (pos, opt_v) in values.into_iter().enumerate() {
            match opt_v {
                Some(v) => out.push(v),
                None => {
                    return Err(HarsanyiError::MissingCoalitionObservation(
                        self.mask_to_ids(ideals[pos]),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Compute exact Myerson-DAG Shapley attribution, 2nd-order Shapley–Taylor interactions,
    /// core stability excess, and optimal ancestor-closed deadweight pruning.
    pub fn attribute_and_prune(
        &self,
        observations: &[CoalitionObservation],
    ) -> Result<AttributionReport, HarsanyiError> {
        let ideals = self.enumerate_closed_masks()?;
        let vals = self.parse_observations(observations, &ideals)?;
        let n = self.nodes.len();
        let num_ideals = ideals.len();

        // Exact Möbius inversion (Harsanyi dividends) over order-ideal lattice D(G):
        // Since ideals are sorted by cardinality, every proper subset C' of C precedes C!
        let mut dividends = vec![0.0_f64; num_ideals];
        for k in 0..num_ideals {
            let c_mask = ideals[k];
            let mut sub_sum = NeumaierSum::default();
            for j in 0..k {
                let sub_mask = ideals[j];
                if (sub_mask & c_mask) == sub_mask {
                    sub_sum.add(dividends[j]);
                }
            }
            dividends[k] = vals[k] - sub_sum.total();
        }

        // Exact Shapley values phi_i(v^G) = sum_{C in D(G), i in C} Delta_v(C) / |C|
        // and 2nd-order Shapley-Taylor pairwise interactions I_{ij}(v^G) = sum_{C >= {i,j}} 2 * Delta_v(C) / (|C| * (|C| - 1))
        let mut phi = vec![NeumaierSum::default(); n];
        let mut inter_mat = vec![NeumaierSum::default(); n * n];

        for k in 0..num_ideals {
            let mask = ideals[k];
            let card = mask.count_ones() as usize;
            if card == 0 {
                continue;
            }
            let div = dividends[k];
            let share1 = div / (card as f64);
            for (i, phi_i) in phi.iter_mut().enumerate() {
                if (mask & (1u64 << i)) != 0 {
                    phi_i.add(share1);
                }
            }
            if card >= 2 {
                let share2 = (2.0 * div) / ((card * (card - 1)) as f64);
                for i in 0..n {
                    if (mask & (1u64 << i)) == 0 {
                        continue;
                    }
                    for j in (i + 1)..n {
                        if (mask & (1u64 << j)) != 0 {
                            inter_mat[i * n + j].add(share2);
                        }
                    }
                }
            }
        }

        let phi_vec: Vec<f64> = phi.into_iter().map(NeumaierSum::total).collect();
        let mut shapley_values = BTreeMap::new();
        let mut net_contributions = BTreeMap::new();
        let mut marginal_deadweight_ids = Vec::new();
        let mut pos_sum = NeumaierSum::default();

        for (i, node) in self.nodes.iter().enumerate() {
            let p = phi_vec[i];
            let net = p - node.cost;
            shapley_values.insert(node.id.clone(), p);
            net_contributions.insert(node.id.clone(), net);
            if net < -TIE_EPS {
                marginal_deadweight_ids.push(node.id.clone());
            }
            if p > 0.0 {
                pos_sum.add(p);
            }
        }

        let mut karma_shares = BTreeMap::new();
        let denom = pos_sum.total();
        for (i, node) in self.nodes.iter().enumerate() {
            let w = if denom > 0.0 {
                phi_vec[i].max(0.0) / denom
            } else {
                0.0
            };
            karma_shares.insert(node.id.clone(), w);
        }

        let mut interactions = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                let val = inter_mat[i * n + j].total();
                interactions.push(PairwiseInteraction {
                    agent_a: self.nodes[i].id.clone(),
                    agent_b: self.nodes[j].id.clone(),
                    interaction: val,
                });
            }
        }
        interactions.sort_by(|a, b| {
            b.interaction
                .abs()
                .total_cmp(&a.interaction.abs())
                .then_with(|| a.agent_a.cmp(&b.agent_a))
                .then_with(|| a.agent_b.cmp(&b.agent_b))
        });

        // Optimal ancestor-closed sub-pipeline C* = argmax_{C in D(G)} [v(C) - sum_{i in C} c_i]
        // (Tie-breaking in favor of smaller cardinality / lower cost!)
        let empty_val = vals[0];
        let full_mask = (1u64 << n) - 1;
        let mut full_gross_value = empty_val;
        let mut full_total_cost = 0.0_f64;
        for (i, node) in self.nodes.iter().enumerate() {
            if (full_mask & (1u64 << i)) != 0 {
                full_total_cost += node.cost;
            }
        }

        let mut best_idx = 0usize;
        let mut best_net = f64::NEG_INFINITY;
        let mut best_cost = f64::INFINITY;
        let mut max_core_excess = f64::NEG_INFINITY;

        for (k, &mask) in ideals.iter().enumerate() {
            let mut c_cost = 0.0_f64;
            let mut c_phi = 0.0_f64;
            for (i, node) in self.nodes.iter().enumerate() {
                if (mask & (1u64 << i)) != 0 {
                    c_cost += node.cost;
                    c_phi += phi_vec[i];
                }
            }
            if mask == full_mask {
                full_gross_value = vals[k];
            }
            let net = vals[k] - c_cost;
            if net > best_net + TIE_EPS
                || ((net - best_net).abs() <= TIE_EPS && c_cost < best_cost - TIE_EPS)
            {
                best_net = net;
                best_cost = c_cost;
                best_idx = k;
            }

            if mask != 0 && mask != full_mask {
                let excess = (vals[k] - empty_val) - c_phi;
                if excess > max_core_excess {
                    max_core_excess = excess;
                }
            }
        }
        if max_core_excess == f64::NEG_INFINITY {
            max_core_excess = 0.0;
        }

        let opt_mask = ideals[best_idx];
        let optimal_coalition = self.mask_to_ids(opt_mask);
        let pruned_ids = self.mask_to_ids(full_mask & !opt_mask);

        Ok(AttributionReport {
            shapley_values,
            net_contributions,
            karma_shares,
            interactions,
            marginal_deadweight_ids,
            optimal_coalition,
            pruned_ids,
            full_gross_value,
            full_total_cost,
            full_net_welfare: full_gross_value - full_total_cost,
            optimal_gross_value: vals[best_idx],
            optimal_total_cost: best_cost,
            optimal_net_welfare: best_net,
            max_core_excess,
        })
    }

    /// Antithetic `SplitMix64` permutation Monte Carlo estimator for Myerson-DAG Shapley values.
    pub fn estimate_shapley_mc(
        &self,
        observations: &[CoalitionObservation],
        num_permutations: usize,
        seed: u64,
    ) -> Result<MonteCarloReport, HarsanyiError> {
        if num_permutations == 0 {
            return Err(HarsanyiError::InvalidPermutationCount(0));
        }
        let ideals = self.enumerate_closed_masks()?;
        let vals = self.parse_observations(observations, &ideals)?;
        let mut mask_to_val = BTreeMap::new();
        for (&m, &v) in ideals.iter().zip(vals.iter()) {
            mask_to_val.insert(m, v);
        }

        let n = self.nodes.len();
        let pairs = num_permutations.div_ceil(2);
        let mut mean = vec![0.0_f64; n];
        let mut m2 = vec![0.0_f64; n];
        let mut perm: Vec<usize> = (0..n).collect();
        let mut rng_state = seed ^ 0xA5A5_5A5A_F0F0_0F0F;

        for p_idx in 0..pairs {
            // Fisher-Yates shuffle via deterministic SplitMix64
            for i in (1..n).rev() {
                rng_state = splitmix64_step(rng_state);
                let j = (rng_state as usize) % (i + 1);
                perm.swap(i, j);
            }

            // Forward + antithetic reverse pair averaged as one variance-reduced sample!
            let mut pair_contrib = vec![0.0_f64; n];
            for dir in 0..2 {
                let mut raw_mask = 0u64;
                let mut prev_eff = 0u64;
                let mut prev_val = mask_to_val[&0];
                for step in 0..n {
                    let node_i = if dir == 0 {
                        perm[step]
                    } else {
                        perm[n - 1 - step]
                    };
                    raw_mask |= 1u64 << node_i;
                    let eff = self.effective_mask(raw_mask);
                    let cur_val = if eff == prev_eff {
                        prev_val
                    } else {
                        mask_to_val[&eff]
                    };
                    pair_contrib[node_i] += 0.5 * (cur_val - prev_val);
                    prev_eff = eff;
                    prev_val = cur_val;
                }
            }

            let count_f = (p_idx + 1) as f64;
            for i in 0..n {
                let delta = pair_contrib[i] - mean[i];
                mean[i] += delta / count_f;
                let delta2 = pair_contrib[i] - mean[i];
                m2[i] += delta * delta2;
            }
        }

        let mut shapley_estimates = BTreeMap::new();
        let mut standard_errors = BTreeMap::new();
        let mut net_contributions = BTreeMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            let se = if pairs > 1 {
                (m2[i] / ((pairs * (pairs - 1)) as f64)).sqrt()
            } else {
                0.0
            };
            shapley_estimates.insert(node.id.clone(), mean[i]);
            standard_errors.insert(node.id.clone(), se);
            net_contributions.insert(node.id.clone(), mean[i] - node.cost);
        }

        Ok(MonteCarloReport {
            shapley_estimates,
            standard_errors,
            net_contributions,
            permutations_evaluated: pairs * 2,
        })
    }

    /// Serialize engine DAG configuration into deterministic bytes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(SNAP_HARSANYI);
        write_u64(&mut buf, self.nodes.len() as u64);
        for node in &self.nodes {
            write_str(&mut buf, &node.id);
            write_f64(&mut buf, node.cost);
            write_u64(&mut buf, node.dependencies.len() as u64);
            for dep in &node.dependencies {
                write_str(&mut buf, dep);
            }
        }
        buf
    }

    /// Restore [`AttributionEngine`] from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HarsanyiError> {
        let mut cur = 0usize;
        if bytes.len() < 4 || &bytes[0..4] != SNAP_HARSANYI {
            return Err(HarsanyiError::CorruptedSnapshot("invalid magic header"));
        }
        cur += 4;
        let count = usize::try_from(read_u64(bytes, &mut cur)?)
            .map_err(|_| HarsanyiError::CorruptedSnapshot("node count overflow"))?;
        if count == 0 || count > 63 {
            return Err(HarsanyiError::CorruptedSnapshot("invalid node count"));
        }
        let mut nodes = Vec::with_capacity(count);
        for _ in 0..count {
            let id = read_str(bytes, &mut cur)?;
            let cost = read_f64(bytes, &mut cur)?;
            let nd = usize::try_from(read_u64(bytes, &mut cur)?)
                .map_err(|_| HarsanyiError::CorruptedSnapshot("dependency count overflow"))?;
            if nd > 63 {
                return Err(HarsanyiError::CorruptedSnapshot("invalid dependency count"));
            }
            let mut deps = Vec::with_capacity(nd);
            for _ in 0..nd {
                deps.push(read_str(bytes, &mut cur)?);
            }
            nodes.push(AgentNode::new(id, cost, deps)?);
        }
        if cur != bytes.len() {
            return Err(HarsanyiError::CorruptedSnapshot("trailing bytes"));
        }
        Self::new(nodes)
    }
}

/// Stratified Owen Monte Carlo Shapley report with 95% confidence
/// intervals, produced by [`AttributionEngine::estimate_shapley_owen`]
/// when the order-ideal lattice is too large to enumerate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OwenReport {
    /// Estimated Shapley value per agent.
    pub shapley_estimates: BTreeMap<String, f64>,
    /// Standard error of each estimate.
    pub standard_errors: BTreeMap<String, f64>,
    /// Lower end of each 95% interval, the estimate minus 1.96 standard errors.
    pub ci95_lower: BTreeMap<String, f64>,
    /// Upper end of each 95% interval, the estimate plus 1.96 standard errors.
    pub ci95_upper: BTreeMap<String, f64>,
    /// Each estimate minus the agent's cost.
    pub net_contributions: BTreeMap<String, f64>,
    /// Number of equal-width strata the inclusion probability was split into.
    pub strata: usize,
    /// Samples drawn in each stratum.
    pub samples_per_stratum: usize,
    /// Number of times the value function was called.
    pub oracle_evaluations: usize,
}

/// Outcome of [`AttributionEngine::attribute_with_fallback`]: the
/// exact lattice report when the ideal count fits the engine's
/// cap, the Owen estimate when it does not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AttributionOutcome {
    /// The ideal count fit under the cap, so the exact lattice report was computed.
    Exact(AttributionReport),
    /// The ideal count exceeded the cap, so the stratified Owen estimate was used.
    Estimated(OwenReport),
}

impl AttributionEngine {
    /// Stratified Owen (multilinear-extension) Monte Carlo estimator
    /// for Myerson-DAG Shapley values, driven by a value oracle over
    /// ancestor-closed coalitions instead of a full observation
    /// table, so it runs on DAGs whose ideal lattice cannot be
    /// enumerated (wide graphs at `n = 30` and beyond).
    ///
    /// The estimator integrates the diagonal derivative of the
    /// game's multilinear extension over the ideal lattice,
    /// `F(x) = sum_C Delta(C) prod_{i in C} x_i` (the extension
    /// whose Owen value is exactly the dividend Shapley value the
    /// exact solver computes). At level `q` each sample includes
    /// every agent independently with probability `q`, forming a
    /// set `R`; agent `i`'s marginal is scored through the
    /// interior extension `w(S) = v(largest ideal inside S)` as
    /// `w(R + i) - w(R - i)`, which keeps every oracle call on an
    /// order ideal. Stratifying `q` over `strata` equal intervals
    /// and averaging within strata gives per-agent standard
    /// errors and 95% confidence intervals from the stratified
    /// variance.
    pub fn estimate_shapley_owen(
        &self,
        value: &dyn Fn(&[String]) -> f64,
        strata: usize,
        samples_per_stratum: usize,
        seed: u64,
    ) -> Result<OwenReport, HarsanyiError> {
        if strata == 0 || samples_per_stratum < 2 {
            return Err(HarsanyiError::InvalidOwenParams {
                strata,
                samples_per_stratum,
            });
        }
        let n = self.nodes.len();
        let evals = std::cell::Cell::new(0usize);
        // Interior extension: evaluate the oracle on the largest
        // ideal contained in `mask`, found by repeatedly dropping
        // members whose ancestors are not all present.
        let oracle = |mask: u64| -> Result<f64, HarsanyiError> {
            let mut inner = mask;
            loop {
                let mut rest = inner;
                let mut dropped = false;
                while rest != 0 {
                    let i = rest.trailing_zeros() as usize;
                    if (inner & self.ancestor_masks[i]) != self.ancestor_masks[i] {
                        inner &= !(1u64 << i);
                        dropped = true;
                    }
                    rest &= rest - 1;
                }
                if !dropped {
                    break;
                }
            }
            evals.set(evals.get() + 1);
            let v = value(&self.mask_to_ids(inner));
            if !v.is_finite() {
                return Err(HarsanyiError::InvalidCoalitionValue(v));
            }
            Ok(v)
        };

        let mut rng_state = seed ^ 0x3C6E_F372_FE94_F82B;
        let k_f = strata as f64;
        let mut est = vec![0.0_f64; n];
        let mut var_sum = vec![0.0_f64; n];
        for k in 0..strata {
            let mut mean = vec![0.0_f64; n];
            let mut m2 = vec![0.0_f64; n];
            for s in 0..samples_per_stratum {
                let q = (k as f64 + next_unit(&mut rng_state)) / k_f;
                let mut r_mask = 0u64;
                for i in 0..n {
                    if next_unit(&mut rng_state) <= q {
                        r_mask |= 1u64 << i;
                    }
                }
                let count_f = (s + 1) as f64;
                for i in 0..n {
                    let marg = oracle(r_mask | (1u64 << i))? - oracle(r_mask & !(1u64 << i))?;
                    let delta = marg - mean[i];
                    mean[i] += delta / count_f;
                    let delta2 = marg - mean[i];
                    m2[i] += delta * delta2;
                }
            }
            let s_f = samples_per_stratum as f64;
            for i in 0..n {
                est[i] += mean[i] / k_f;
                var_sum[i] += (m2[i] / (s_f - 1.0)) / s_f;
            }
        }

        let mut shapley_estimates = BTreeMap::new();
        let mut standard_errors = BTreeMap::new();
        let mut ci95_lower = BTreeMap::new();
        let mut ci95_upper = BTreeMap::new();
        let mut net_contributions = BTreeMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            let se = (var_sum[i] / (k_f * k_f)).sqrt();
            shapley_estimates.insert(node.id.clone(), est[i]);
            standard_errors.insert(node.id.clone(), se);
            ci95_lower.insert(node.id.clone(), est[i] - 1.96 * se);
            ci95_upper.insert(node.id.clone(), est[i] + 1.96 * se);
            net_contributions.insert(node.id.clone(), est[i] - node.cost);
        }
        Ok(OwenReport {
            shapley_estimates,
            standard_errors,
            ci95_lower,
            ci95_upper,
            net_contributions,
            strata,
            samples_per_stratum,
            oracle_evaluations: evals.get(),
        })
    }

    /// Attribute with automatic fallback: when the DAG's ideal
    /// count fits the engine's `max_ideals` cap, evaluate the
    /// oracle on every ideal and run the exact lattice solver;
    /// when it does not, switch to the stratified Owen estimator.
    /// Either way the caller supplies only a value oracle, never
    /// an exponential observation table.
    pub fn attribute_with_fallback(
        &self,
        value: &dyn Fn(&[String]) -> f64,
        strata: usize,
        samples_per_stratum: usize,
        seed: u64,
    ) -> Result<AttributionOutcome, HarsanyiError> {
        if self.count_ideals_up_to(self.max_ideals as u64) <= self.max_ideals as u64 {
            let ideals = self.enumerate_closed_masks()?;
            let mut observations = Vec::with_capacity(ideals.len());
            for &m in &ideals {
                let members = self.mask_to_ids(m);
                let v = value(&members);
                observations.push(CoalitionObservation::new(members, v)?);
            }
            Ok(AttributionOutcome::Exact(
                self.attribute_and_prune(&observations)?,
            ))
        } else {
            Ok(AttributionOutcome::Estimated(self.estimate_shapley_owen(
                value,
                strata,
                samples_per_stratum,
                seed,
            )?))
        }
    }
}

#[inline]
fn next_unit(state: &mut u64) -> f64 {
    *state = splitmix64_step(*state);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

#[inline]
fn splitmix64_step(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

#[inline]
fn read_u64(bytes: &[u8], cur: &mut usize) -> Result<u64, HarsanyiError> {
    if *cur + 8 > bytes.len() {
        return Err(HarsanyiError::CorruptedSnapshot(
            "unexpected EOF reading u64",
        ));
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&bytes[*cur..*cur + 8]);
    *cur += 8;
    Ok(u64::from_le_bytes(arr))
}

#[inline]
fn read_f64(bytes: &[u8], cur: &mut usize) -> Result<f64, HarsanyiError> {
    if *cur + 8 > bytes.len() {
        return Err(HarsanyiError::CorruptedSnapshot(
            "unexpected EOF reading f64",
        ));
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&bytes[*cur..*cur + 8]);
    *cur += 8;
    Ok(f64::from_le_bytes(arr))
}

#[inline]
fn read_str(bytes: &[u8], cur: &mut usize) -> Result<String, HarsanyiError> {
    let len = read_u64(bytes, cur)? as usize;
    if len > 1_000_000 || *cur + len > bytes.len() {
        return Err(HarsanyiError::CorruptedSnapshot("invalid string length"));
    }
    let s = std::str::from_utf8(&bytes[*cur..*cur + len])
        .map_err(|_| HarsanyiError::CorruptedSnapshot("invalid UTF-8 string"))?
        .to_owned();
    *cur += len;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapley_efficiency_null_player_symmetry_and_mc_convergence() {
        let nodes = vec![
            AgentNode::new("plan", 1.0, vec![]).unwrap(),
            AgentNode::new("ret_a", 3.0, vec!["plan".into()]).unwrap(),
            AgentNode::new("ret_b", 3.0, vec!["plan".into()]).unwrap(),
            AgentNode::new("noop", 2.0, vec!["ret_a".into()]).unwrap(),
        ];
        let engine = AttributionEngine::new(nodes).unwrap();

        let obs = vec![
            CoalitionObservation::new(vec![], 2.0).unwrap(),
            CoalitionObservation::new(vec!["plan".into()], 12.0).unwrap(),
            CoalitionObservation::new(vec!["plan".into(), "ret_a".into()], 52.0).unwrap(),
            CoalitionObservation::new(vec!["plan".into(), "ret_b".into()], 52.0).unwrap(),
            CoalitionObservation::new(vec!["plan".into(), "ret_a".into(), "ret_b".into()], 52.0)
                .unwrap(),
            CoalitionObservation::new(vec!["plan".into(), "ret_a".into(), "noop".into()], 52.0)
                .unwrap(),
            CoalitionObservation::new(
                vec!["plan".into(), "ret_a".into(), "ret_b".into(), "noop".into()],
                52.0,
            )
            .unwrap(),
        ];

        let rep = engine.attribute_and_prune(&obs).unwrap();
        // 1. Efficiency: sum_i phi_i == v(V) - v(empty) = 52 - 2 = 50.0
        let total_phi: f64 = rep.shapley_values.values().sum();
        assert!((total_phi - 50.0).abs() < 1e-12);

        // 2. Null player: `noop` adds 0 to every coalition -> phi("noop") == 0.0!
        assert!(rep.shapley_values["noop"].abs() < 1e-12);
        assert!(rep.marginal_deadweight_ids.contains(&"noop".to_owned()));

        // 3. Symmetry of `ret_a` and `ret_b` after removing `noop`? Wait: `noop` hangs off `ret_a`,
        //    but since `noop` has 0 dividend, `ret_a` and `ret_b` have IDENTICAL Shapley values!
        assert!((rep.shapley_values["ret_a"] - rep.shapley_values["ret_b"]).abs() < 1e-12);

        // 4. Negative interaction between redundant `ret_a` and `ret_b`:
        let ab = rep
            .interactions
            .iter()
            .find(|x| x.agent_a == "ret_a" && x.agent_b == "ret_b")
            .unwrap();
        assert!(ab.interaction < -10.0);

        // 5. Optimal coalition prunes both `noop` AND one redundant clone (`ret_b`)!
        assert_eq!(rep.optimal_coalition.len(), 2);
        assert!(rep.optimal_net_welfare > rep.full_net_welfare + 4.9);

        // 6. Antithetic MC converges closely to exact Möbius values!
        let mc = engine.estimate_shapley_mc(&obs, 4_000, 42).unwrap();
        for (k, &exact_v) in &rep.shapley_values {
            assert!(
                (mc.shapley_estimates[k] - exact_v).abs() < 0.8,
                "MC mismatch on {k}: {} vs {exact_v}",
                mc.shapley_estimates[k]
            );
        }

        let snap = engine.to_bytes();
        assert_eq!(engine, AttributionEngine::from_bytes(&snap).unwrap());
    }
}
