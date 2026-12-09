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


def _chain_engine() -> harsanyi.AttributionEngine:
    return harsanyi.AttributionEngine(
        [
            harsanyi.AgentNode("a", cost=1.0),
            harsanyi.AgentNode("b", cost=2.0, dependencies=["a"]),
            harsanyi.AgentNode("c", cost=3.0, dependencies=["b"]),
        ]
    )


def _chain_obs(
    engine: harsanyi.AttributionEngine, scale: float = 1.0
) -> list[harsanyi.CoalitionObservation]:
    values = {(): 0.0, ("a",): 6.0, ("a", "b"): 20.0, ("a", "b", "c"): 45.0}
    return [
        harsanyi.CoalitionObservation(list(m), v * scale)
        for m, v in values.items()
        if list(m) in engine.feasible_coalitions()
    ]


def test_chain_feasible_coalitions_are_prefixes() -> None:
    engine = _chain_engine()
    assert engine.feasible_coalitions() == [[], ["a"], ["a", "b"], ["a", "b", "c"]]
    assert engine.effective_coalition(["c"]) == []
    assert engine.effective_coalition(["a", "c"]) == ["a"]


def test_chain_shapley_exact_values() -> None:
    engine = _chain_engine()
    rep = engine.attribute_and_prune(_chain_obs(engine))
    # Dividends: 6, 14, 25 shared equally among members -> a=6+7+25/3, b=7+25/3, c=25/3
    assert math.isclose(rep.shapley_values["a"], 6.0 + 7.0 + 25.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(rep.shapley_values["b"], 7.0 + 25.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(rep.shapley_values["c"], 25.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(sum(rep.shapley_values.values()), 45.0, abs_tol=1e-12)


def test_net_contributions_subtract_costs() -> None:
    engine = _chain_engine()
    rep = engine.attribute_and_prune(_chain_obs(engine))
    for node, cost in (("a", 1.0), ("b", 2.0), ("c", 3.0)):
        assert math.isclose(
            rep.net_contributions[node], rep.shapley_values[node] - cost, abs_tol=1e-12
        )


def test_missing_observation_raises() -> None:
    engine = _chain_engine()
    obs = _chain_obs(engine)[:-1]
    with pytest.raises(ValueError):
        engine.attribute_and_prune(obs)


def test_duplicate_observation_raises() -> None:
    engine = _chain_engine()
    obs = _chain_obs(engine)
    obs.append(harsanyi.CoalitionObservation([], 1.0))
    with pytest.raises(ValueError):
        engine.attribute_and_prune(obs)


def test_unknown_dependency_and_duplicate_ids_raise() -> None:
    with pytest.raises(ValueError):
        harsanyi.AttributionEngine([harsanyi.AgentNode("a", dependencies=["ghost"])])
    with pytest.raises(ValueError):
        harsanyi.AttributionEngine([harsanyi.AgentNode("a"), harsanyi.AgentNode("a")])


def test_mc_deterministic_per_seed_and_zero_permutations_rejected() -> None:
    engine = _chain_engine()
    obs = _chain_obs(engine)
    mc1 = engine.estimate_shapley_mc(obs, num_permutations=200, seed=7)
    mc2 = engine.estimate_shapley_mc(obs, num_permutations=200, seed=7)
    assert mc1.shapley_estimates == mc2.shapley_estimates
    assert mc1.permutations_evaluated == 200
    with pytest.raises(ValueError):
        engine.estimate_shapley_mc(obs, num_permutations=0, seed=7)


def test_additivity_of_shapley_values() -> None:
    engine = _chain_engine()
    r1 = engine.attribute_and_prune(_chain_obs(engine, scale=1.0))
    r2 = engine.attribute_and_prune(_chain_obs(engine, scale=2.0))
    for node in ("a", "b", "c"):
        assert math.isclose(r2.shapley_values[node], 2.0 * r1.shapley_values[node], abs_tol=1e-9)


def test_node_and_observation_accessors() -> None:
    node = harsanyi.AgentNode("x", cost=2.5, dependencies=["y"])
    assert node.id == "x"
    assert node.cost == 2.5
    assert node.dependencies == ["y"]
    obs = harsanyi.CoalitionObservation(["x"], 3.25)
    assert obs.members == ["x"]
    assert obs.value == 3.25
    with pytest.raises(ValueError):
        harsanyi.AgentNode("bad", cost=float("nan"))


def test_max_ideals_guard_separates_chain_from_antichain() -> None:
    chain_nodes = [
        harsanyi.AgentNode(
            f"a{i}", cost=1.0, dependencies=[f"a{i - 1}"] if i else []
        )
        for i in range(30)
    ]
    chain = harsanyi.AttributionEngine(chain_nodes)
    assert chain.count_ideals_up_to(10**9) == 31
    assert len(chain.feasible_coalitions()) == 31

    anti = harsanyi.AttributionEngine(
        [harsanyi.AgentNode(f"a{i}", cost=1.0) for i in range(30)]
    )
    assert anti.count_ideals_up_to(1000) == 1001
    with pytest.raises(ValueError, match="max_ideals"):
        anti.feasible_coalitions()

    capped = harsanyi.AttributionEngine.with_max_ideals(
        [harsanyi.AgentNode(f"a{i}", cost=1.0) for i in range(10)], 100
    )
    assert capped.max_ideals == 100
    with pytest.raises(ValueError):
        capped.feasible_coalitions()


def test_owen_estimator_and_fallback_branches() -> None:
    nodes = [
        harsanyi.AgentNode("plan", cost=1.0),
        harsanyi.AgentNode("ret_a", cost=3.0, dependencies=["plan"]),
        harsanyi.AgentNode("ret_b", cost=3.0, dependencies=["plan"]),
        harsanyi.AgentNode("noop", cost=2.0, dependencies=["ret_a"]),
    ]
    engine = harsanyi.AttributionEngine(nodes)
    values = {
        tuple(sorted(c)): float(3 * len(c) + (7 if "noop" in c else 0))
        for c in engine.feasible_coalitions()
    }

    def oracle(members: list[str]) -> float:
        return values[tuple(sorted(members))]

    observations = [
        harsanyi.CoalitionObservation(list(c), v) for c, v in values.items()
    ]
    exact = engine.attribute_and_prune(observations)
    est = engine.estimate_shapley_owen(oracle, strata=25, samples_per_stratum=60, seed=5)
    for agent, phi in exact.shapley_values.items():
        assert abs(est.shapley_estimates[agent] - phi) <= (
            4.0 * est.standard_errors[agent] + 0.75
        )
        assert est.ci95_lower[agent] <= est.shapley_estimates[agent] <= est.ci95_upper[agent]

    small = engine.attribute_with_fallback(oracle, strata=5, samples_per_stratum=5, seed=1)
    assert isinstance(small, harsanyi.AttributionReport)
    assert small.shapley_values == exact.shapley_values

    anti = harsanyi.AttributionEngine(
        [harsanyi.AgentNode(f"a{i}", cost=0.0) for i in range(25)]
    )
    wide = anti.attribute_with_fallback(
        lambda members: float(len(members) ** 2),
        strata=25,
        samples_per_stratum=40,
        seed=99,
    )
    assert isinstance(wide, harsanyi.OwenReport)
    for agent, e in wide.shapley_estimates.items():
        assert abs(e - 25.0) <= 4.0 * wide.standard_errors[agent] + 1.0


def test_too_many_nodes_reports_63_limit() -> None:
    import pytest
    from harsanyi import AgentNode, AttributionEngine

    nodes = [AgentNode(f"n_{i}", cost=0.1) for i in range(64)]
    with pytest.raises(ValueError, match="at most 63 nodes"):
        AttributionEngine(nodes)

def test_version() -> None:
    import harsanyi
    assert isinstance(harsanyi.__version__, str)
    assert harsanyi.__version__ == "0.4.1"
