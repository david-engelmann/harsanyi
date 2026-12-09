"""Counterfactual DAG Shapley credit assignment, interaction indices, and deadweight agent pruning."""

from ._harsanyi import (
    AgentNode,
    AttributionEngine,
    AttributionReport,
    CoalitionObservation,
    MonteCarloReport,
    OwenReport,
    PairwiseInteraction,
)

__version__ = "0.4.1"

__all__ = [
    "AgentNode",
    "AttributionEngine",
    "AttributionReport",
    "CoalitionObservation",
    "MonteCarloReport",
    "OwenReport",
    "PairwiseInteraction",
]
