"""Credit, interactions and the core for a pipeline with two redundant retrievers.

A planner feeds two retrievers, `web_search` and `doc_search`, and a writer.
Either retriever alone adds 20 to the answer's value, but both together add
only 24, because they mostly find the same evidence. The writer adds 10 when
at least one retriever ran and 2 otherwise.

The script lists every runnable sub-pipeline, scores each with that value
rule, attributes credit with `attribute_and_prune`, and then saves and
restores the engine to show the snapshot gives the same report.
"""

from __future__ import annotations

import pickle

import harsanyi

NODES = [
    harsanyi.AgentNode("planner", cost=1.0),
    harsanyi.AgentNode("web_search", cost=4.5, dependencies=["planner"]),
    harsanyi.AgentNode("doc_search", cost=3.0, dependencies=["planner"]),
    harsanyi.AgentNode("writer", cost=2.0, dependencies=["planner"]),
]


def value(members: list[str]) -> float:
    """Value of a runnable sub-pipeline."""
    if "planner" not in members:
        return 0.0
    v = 5.0
    retrievers = sum(1 for r in ("web_search", "doc_search") if r in members)
    v += {0: 0.0, 1: 20.0, 2: 24.0}[retrievers]
    if "writer" in members:
        v += 10.0 if retrievers else 2.0
    return v


def main() -> None:
    engine = harsanyi.AttributionEngine(NODES)
    coalitions = engine.feasible_coalitions()
    print(f"runnable sub-pipelines: {len(coalitions)}")
    observations = [harsanyi.CoalitionObservation(c, value(c)) for c in coalitions]
    report = engine.attribute_and_prune(observations)

    print("credit:", {k: round(v, 4) for k, v in report.shapley_values.items()})
    print("credit minus cost:", {k: round(v, 4) for k, v in report.net_contributions.items()})
    print("karma shares:", {k: round(v, 4) for k, v in report.karma_shares.items()})
    for pair in report.interactions:
        print(f"interaction {pair.agent_a} x {pair.agent_b}: {pair.interaction:+.4f}")
    print("credit below cost:", report.marginal_deadweight_ids)
    print(
        f"full pipeline: value {report.full_gross_value:.2f}  cost {report.full_total_cost:.2f}  "
        f"net {report.full_net_welfare:.2f}"
    )
    print(
        f"best sub-pipeline {report.optimal_coalition}: value {report.optimal_gross_value:.2f}  "
        f"cost {report.optimal_total_cost:.2f}  net {report.optimal_net_welfare:.2f}  pruned {report.pruned_ids}"
    )
    print(f"max core excess: {report.max_core_excess:.4f}")

    restored = harsanyi.AttributionEngine.from_bytes(engine.to_bytes())
    copied = pickle.loads(pickle.dumps(engine))
    same = all(
        e.attribute_and_prune(observations).shapley_values == report.shapley_values for e in (restored, copied)
    )
    print(f"snapshot and pickle give the same credit: {same}")


if __name__ == "__main__":
    main()
