#![warn(missing_docs)]
//! Python bindings for the `harsanyi` DAG credit attribution and pruning engine.

use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

use ::harsanyi as core;

fn to_py_err(err: core::HarsanyiError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// One step in a pipeline DAG, with its execution cost and required upstream dependencies.
#[pyclass(module = "harsanyi._harsanyi", frozen, from_py_object)]
#[derive(Clone)]
pub struct AgentNode {
    pub(crate) inner: core::AgentNode,
}

#[pymethods]
impl AgentNode {
    #[new]
    #[pyo3(signature = (id, cost=0.0, dependencies=None))]
    fn new(id: String, cost: f64, dependencies: Option<Vec<String>>) -> PyResult<Self> {
        let inner =
            core::AgentNode::new(id, cost, dependencies.unwrap_or_default()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn cost(&self) -> f64 {
        self.inner.cost
    }

    #[getter]
    fn dependencies(&self) -> Vec<String> {
        self.inner.dependencies.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "AgentNode(id={:?}, cost={}, dependencies={:?})",
            self.inner.id, self.inner.cost, self.inner.dependencies
        )
    }
}

/// Measured gross value of one ancestor-closed subset of pipeline nodes.
#[pyclass(module = "harsanyi._harsanyi", frozen, from_py_object)]
#[derive(Clone)]
pub struct CoalitionObservation {
    pub(crate) inner: core::CoalitionObservation,
}

#[pymethods]
impl CoalitionObservation {
    #[new]
    fn new(members: Vec<String>, value: f64) -> PyResult<Self> {
        let inner = core::CoalitionObservation::new(members, value).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn members(&self) -> Vec<String> {
        self.inner.members.clone()
    }

    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    fn __repr__(&self) -> String {
        format!(
            "CoalitionObservation(members={:?}, value={:.4})",
            self.inner.members, self.inner.value
        )
    }
}

/// Pairwise Shapley-Taylor interaction index between two pipeline nodes.
#[pyclass(module = "harsanyi._harsanyi", frozen, from_py_object)]
#[derive(Clone)]
pub struct PairwiseInteraction {
    inner: core::PairwiseInteraction,
}

#[pymethods]
impl PairwiseInteraction {
    #[getter]
    fn agent_a(&self) -> &str {
        &self.inner.agent_a
    }

    #[getter]
    fn agent_b(&self) -> &str {
        &self.inner.agent_b
    }

    #[getter]
    fn interaction(&self) -> f64 {
        self.inner.interaction
    }

    fn __repr__(&self) -> String {
        format!(
            "PairwiseInteraction(agent_a={:?}, agent_b={:?}, interaction={:.4})",
            self.inner.agent_a, self.inner.agent_b, self.inner.interaction
        )
    }
}

/// Exact order-ideal Harsanyi attribution, pairwise interactions, core check, and optimal sub-DAG pruning report.
#[pyclass(module = "harsanyi._harsanyi", frozen, from_py_object)]
#[derive(Clone)]
pub struct AttributionReport {
    inner: core::AttributionReport,
}

#[pymethods]
impl AttributionReport {
    #[getter]
    fn shapley_values(&self) -> BTreeMap<String, f64> {
        self.inner.shapley_values.clone()
    }

    #[getter]
    fn net_contributions(&self) -> BTreeMap<String, f64> {
        self.inner.net_contributions.clone()
    }

    #[getter]
    fn karma_shares(&self) -> BTreeMap<String, f64> {
        self.inner.karma_shares.clone()
    }

    #[getter]
    fn interactions(&self) -> Vec<PairwiseInteraction> {
        self.inner
            .interactions
            .iter()
            .cloned()
            .map(|inner| PairwiseInteraction { inner })
            .collect()
    }

    #[getter]
    fn marginal_deadweight_ids(&self) -> Vec<String> {
        self.inner.marginal_deadweight_ids.clone()
    }

    #[getter]
    fn optimal_coalition(&self) -> Vec<String> {
        self.inner.optimal_coalition.clone()
    }

    #[getter]
    fn pruned_ids(&self) -> Vec<String> {
        self.inner.pruned_ids.clone()
    }

    #[getter]
    fn full_gross_value(&self) -> f64 {
        self.inner.full_gross_value
    }

    #[getter]
    fn full_total_cost(&self) -> f64 {
        self.inner.full_total_cost
    }

    #[getter]
    fn full_net_welfare(&self) -> f64 {
        self.inner.full_net_welfare
    }

    #[getter]
    fn optimal_gross_value(&self) -> f64 {
        self.inner.optimal_gross_value
    }

    #[getter]
    fn optimal_total_cost(&self) -> f64 {
        self.inner.optimal_total_cost
    }

    #[getter]
    fn optimal_net_welfare(&self) -> f64 {
        self.inner.optimal_net_welfare
    }

    #[getter]
    fn max_core_excess(&self) -> f64 {
        self.inner.max_core_excess
    }

    fn __repr__(&self) -> String {
        format!(
            "AttributionReport(optimal_coalition={:?}, pruned_ids={:?}, optimal_net_welfare={:.4})",
            self.inner.optimal_coalition, self.inner.pruned_ids, self.inner.optimal_net_welfare
        )
    }
}

/// Antithetic permutation Monte Carlo Shapley estimate and standard errors.
#[pyclass(module = "harsanyi._harsanyi", frozen, from_py_object)]
#[derive(Clone)]
pub struct MonteCarloReport {
    inner: core::MonteCarloReport,
}

#[pymethods]
impl MonteCarloReport {
    #[getter]
    fn shapley_estimates(&self) -> BTreeMap<String, f64> {
        self.inner.shapley_estimates.clone()
    }

    #[getter]
    fn standard_errors(&self) -> BTreeMap<String, f64> {
        self.inner.standard_errors.clone()
    }

    #[getter]
    fn net_contributions(&self) -> BTreeMap<String, f64> {
        self.inner.net_contributions.clone()
    }

    #[getter]
    fn permutations_evaluated(&self) -> usize {
        self.inner.permutations_evaluated
    }

    fn __repr__(&self) -> String {
        format!(
            "MonteCarloReport(permutations_evaluated={})",
            self.inner.permutations_evaluated
        )
    }
}

/// Stratified antithetic Owen multilinear Shapley estimate with 95% confidence intervals.
#[pyclass(module = "harsanyi._harsanyi", frozen, from_py_object)]
#[derive(Clone)]
pub struct OwenReport {
    inner: core::OwenReport,
}

#[pymethods]
impl OwenReport {
    #[getter]
    fn shapley_estimates(&self) -> BTreeMap<String, f64> {
        self.inner.shapley_estimates.clone()
    }

    #[getter]
    fn standard_errors(&self) -> BTreeMap<String, f64> {
        self.inner.standard_errors.clone()
    }

    #[getter]
    fn ci95_lower(&self) -> BTreeMap<String, f64> {
        self.inner.ci95_lower.clone()
    }

    #[getter]
    fn ci95_upper(&self) -> BTreeMap<String, f64> {
        self.inner.ci95_upper.clone()
    }

    #[getter]
    fn net_contributions(&self) -> BTreeMap<String, f64> {
        self.inner.net_contributions.clone()
    }

    #[getter]
    fn strata(&self) -> usize {
        self.inner.strata
    }

    #[getter]
    fn samples_per_stratum(&self) -> usize {
        self.inner.samples_per_stratum
    }

    #[getter]
    fn oracle_evaluations(&self) -> usize {
        self.inner.oracle_evaluations
    }

    fn __repr__(&self) -> String {
        format!(
            "OwenReport(strata={}, samples_per_stratum={}, oracle_evaluations={})",
            self.inner.strata, self.inner.samples_per_stratum, self.inner.oracle_evaluations
        )
    }
}

/// Ancestor-closed DAG attribution and deadweight pruning engine.
#[pyclass(module = "harsanyi._harsanyi", frozen, from_py_object)]
#[derive(Clone)]
pub struct AttributionEngine {
    inner: core::AttributionEngine,
}

#[pymethods]
impl AttributionEngine {
    #[new]
    fn new(nodes: Vec<AgentNode>) -> PyResult<Self> {
        let core_nodes = nodes.into_iter().map(|n| n.inner).collect();
        let inner = core::AttributionEngine::new(core_nodes).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn with_max_ideals(nodes: Vec<AgentNode>, max_ideals: usize) -> PyResult<Self> {
        let core_nodes = nodes.into_iter().map(|n| n.inner).collect();
        let inner =
            core::AttributionEngine::with_max_ideals(core_nodes, max_ideals).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn max_ideals(&self) -> usize {
        self.inner.max_ideals()
    }

    fn count_ideals_up_to(&self, cap: u64) -> u64 {
        self.inner.count_ideals_up_to(cap)
    }

    fn effective_coalition(&self, coalition: Vec<String>) -> PyResult<Vec<String>> {
        self.inner
            .effective_coalition(&coalition)
            .map_err(to_py_err)
    }

    fn feasible_coalitions(&self) -> PyResult<Vec<Vec<String>>> {
        self.inner.feasible_coalitions().map_err(to_py_err)
    }

    fn attribute_and_prune(
        &self,
        py: Python<'_>,
        observations: Vec<CoalitionObservation>,
    ) -> PyResult<AttributionReport> {
        let core_obs: Vec<core::CoalitionObservation> =
            observations.into_iter().map(|o| o.inner).collect();
        let inner = py
            .detach(|| self.inner.attribute_and_prune(&core_obs))
            .map_err(to_py_err)?;
        Ok(AttributionReport { inner })
    }

    #[pyo3(signature = (observations, num_permutations=2000, seed=42))]
    fn estimate_shapley_mc(
        &self,
        py: Python<'_>,
        observations: Vec<CoalitionObservation>,
        num_permutations: usize,
        seed: u64,
    ) -> PyResult<MonteCarloReport> {
        let core_obs: Vec<core::CoalitionObservation> =
            observations.into_iter().map(|o| o.inner).collect();
        let inner = py
            .detach(|| {
                self.inner
                    .estimate_shapley_mc(&core_obs, num_permutations, seed)
            })
            .map_err(to_py_err)?;
        Ok(MonteCarloReport { inner })
    }

    #[pyo3(signature = (value_fn, strata=25, samples_per_stratum=40, seed=42))]
    fn estimate_shapley_owen(
        &self,
        value_fn: Py<PyAny>,
        strata: usize,
        samples_per_stratum: usize,
        seed: u64,
    ) -> PyResult<OwenReport> {
        let oracle = |members: &[String]| -> f64 {
            Python::attach(|py| {
                value_fn
                    .call1(py, (members.to_vec(),))
                    .and_then(|r| r.extract::<f64>(py))
                    .unwrap_or(f64::NAN)
            })
        };
        let inner = self
            .inner
            .estimate_shapley_owen(&oracle, strata, samples_per_stratum, seed)
            .map_err(to_py_err)?;
        Ok(OwenReport { inner })
    }

    #[pyo3(signature = (value_fn, strata=25, samples_per_stratum=40, seed=42))]
    fn attribute_with_fallback(
        &self,
        py: Python<'_>,
        value_fn: Py<PyAny>,
        strata: usize,
        samples_per_stratum: usize,
        seed: u64,
    ) -> PyResult<Py<PyAny>> {
        let oracle = |members: &[String]| -> f64 {
            Python::attach(|py| {
                value_fn
                    .call1(py, (members.to_vec(),))
                    .and_then(|r| r.extract::<f64>(py))
                    .unwrap_or(f64::NAN)
            })
        };
        let outcome = self
            .inner
            .attribute_with_fallback(&oracle, strata, samples_per_stratum, seed)
            .map_err(to_py_err)?;
        match outcome {
            core::AttributionOutcome::Exact(inner) => {
                Ok(Py::new(py, AttributionReport { inner })?.into_any())
            }
            core::AttributionOutcome::Estimated(inner) => {
                Ok(Py::new(py, OwenReport { inner })?.into_any())
            }
        }
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(bytes: &[u8]) -> PyResult<Self> {
        let inner = core::AttributionEngine::from_bytes(bytes).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?;
        let payload = PyBytes::new(py, &self.inner.to_bytes());
        Ok((from_bytes, PyTuple::new(py, [payload.into_any()])?))
    }

    fn __repr__(&self) -> String {
        format!("AttributionEngine(nodes={})", self.inner.nodes().len())
    }
}

#[pymodule]
fn _harsanyi(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AgentNode>()?;
    m.add_class::<CoalitionObservation>()?;
    m.add_class::<PairwiseInteraction>()?;
    m.add_class::<AttributionReport>()?;
    m.add_class::<MonteCarloReport>()?;
    m.add_class::<OwenReport>()?;
    m.add_class::<AttributionEngine>()?;
    Ok(())
}
