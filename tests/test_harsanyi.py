"""Tests for harsanyi DAG Shapley attribution, interaction indices, and deadweight pruning."""

from __future__ import annotations

import math
import pickle

import pytest

import harsanyi


def test_dag_shapley_axioms_interactions_and_pruning() -> None:
    nodes = [
        harsanyi.AgentNode("plan", cost=1.0),
        harsanyi.AgentNode("ret_a", cost=3.0, dependencies=["plan"]),
        harsanyi.AgentNode("ret_b", cost=3.0, dependencies=["plan"]),
        harsanyi.AgentNode("noop", cost=2.0, dependencies=["ret_a"]),
    ]
    engine = harsanyi.AttributionEngine(nodes)
    assert engine.effective_coalition(["ret_a", "noop"]) == []
    assert engine.effective_coalition(["plan", "noop"]) == ["plan"]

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

    # Efficiency: sum_i phi_i = 52.0 - 2.0 = 50.0
    assert math.isclose(sum(rep.shapley_values.values()), 50.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(rep.shapley_values["noop"], 0.0, abs_tol=1e-12)
    assert math.isclose(rep.shapley_values["ret_a"], rep.shapley_values["ret_b"], abs_tol=1e-12)
    assert "noop" in rep.marginal_deadweight_ids
    assert len(rep.optimal_coalition) == 2
    assert rep.optimal_net_welfare > rep.full_net_welfare + 4.9

    # Negative interaction between redundant retrievers
    pair = next(
        x for x in rep.interactions if {x.agent_a, x.agent_b} == {"ret_a", "ret_b"}
    )
    assert pair.interaction < -10.0

    # Antithetic Monte Carlo convergence & pickle roundtrip
    mc = engine.estimate_shapley_mc(obs, num_permutations=4_000, seed=99)
    for k, exact_v in rep.shapley_values.items():
        assert abs(mc.shapley_estimates[k] - exact_v) < 0.8

    restored = pickle.loads(pickle.dumps(engine))
    assert restored.feasible_coalitions() == engine.feasible_coalitions()


def test_synergy_positive_interaction_and_validation() -> None:
    nodes = [
        harsanyi.AgentNode("retrieve", cost=1.0),
        harsanyi.AgentNode("rerank", cost=1.0),
    ]
    eng = harsanyi.AttributionEngine(nodes)
    obs = [
        harsanyi.CoalitionObservation([], 0.0),
        harsanyi.CoalitionObservation(["retrieve"], 5.0),
        harsanyi.CoalitionObservation(["rerank"], 0.0),
        harsanyi.CoalitionObservation(["retrieve", "rerank"], 35.0),
    ]
    rep = eng.attribute_and_prune(obs)
    assert rep.interactions[0].interaction > 25.0
    assert rep.max_core_excess <= 1e-12

    with pytest.raises(ValueError, match="cycle"):
        harsanyi.AttributionEngine(
            [
                harsanyi.AgentNode("a", dependencies=["b"]),
                harsanyi.AgentNode("b", dependencies=["a"]),
            ]
        )
