"""Compare the permutation Monte Carlo estimate with exact attribution.

`effective_coalition` trims a set of agents to the part that can run,
dropping any agent whose dependencies are missing. `estimate_shapley_mc`
samples agent orderings that respect the DAG and returns Shapley estimates
with standard errors, from the same observation table that the exact
`attribute_and_prune` uses.
"""

from __future__ import annotations

import harsanyi


def value(members: list[str]) -> float:
    s = set(members)
    v = 10.0 if "planner" in s else 0.0
    v += 12.0 if "retriever_a" in s else 0.0
    v += 12.0 if "retriever_b" in s else 0.0
    if "retriever_a" in s and "retriever_b" in s:
        v -= 8.0  # the two retrievers overlap
    v += 6.0 if "formatter" in s else 0.0
    return v


def main() -> None:
    nodes = [
        harsanyi.AgentNode("planner", cost=1.0),
        harsanyi.AgentNode("retriever_a", cost=2.5, dependencies=["planner"]),
        harsanyi.AgentNode("retriever_b", cost=2.5, dependencies=["planner"]),
        harsanyi.AgentNode("formatter", cost=1.0, dependencies=["retriever_a"]),
    ]
    engine = harsanyi.AttributionEngine(nodes)
    print(f"effective coalition of [planner, formatter, retriever_b]: {engine.effective_coalition(['planner', 'formatter', 'retriever_b'])}")

    observations = [harsanyi.CoalitionObservation(c, value(c)) for c in engine.feasible_coalitions()]
    print(f"{len(observations)} runnable coalitions observed")
    exact = engine.attribute_and_prune(observations)
    mc = engine.estimate_shapley_mc(observations, num_permutations=4000, seed=11)
    print(f"permutations evaluated: {mc.permutations_evaluated}")
    for agent in ["planner", "retriever_a", "retriever_b", "formatter"]:
        print(
            f"  {agent:<12} exact {exact.shapley_values[agent]:7.3f}  "
            f"estimate {mc.shapley_estimates[agent]:7.3f}, standard error {mc.standard_errors[agent]:.3f}"
        )


if __name__ == "__main__":
    main()
