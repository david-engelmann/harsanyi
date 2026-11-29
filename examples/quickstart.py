"""Minimal quickstart for harsanyi counterfactual DAG Shapley attribution & pruning."""

from __future__ import annotations

import harsanyi


def main() -> None:
    nodes = [
        harsanyi.AgentNode("planner", cost=1.0),
        harsanyi.AgentNode("retriever", cost=2.0, dependencies=["planner"]),
        harsanyi.AgentNode("reranker", cost=1.5, dependencies=["retriever"]),
        harsanyi.AgentNode("verbose_polisher", cost=3.5, dependencies=["reranker"]),
    ]
    engine = harsanyi.AttributionEngine(nodes)
    obs = [
        harsanyi.CoalitionObservation([], 0.0),
        harsanyi.CoalitionObservation(["planner"], 8.0),
        harsanyi.CoalitionObservation(["planner", "retriever"], 26.0),
        harsanyi.CoalitionObservation(["planner", "retriever", "reranker"], 62.0),
        harsanyi.CoalitionObservation(
            ["planner", "retriever", "reranker", "verbose_polisher"], 62.4
        ),
    ]
    rep = engine.attribute_and_prune(obs)
    print(f"Shapley values: { {k: round(v, 2) for k, v in rep.shapley_values.items()} }")
    print(f"Pruned agents : {rep.pruned_ids} | Net welfare: {rep.full_net_welfare:.2f} -> {rep.optimal_net_welfare:.2f}")


if __name__ == "__main__":
    main()
