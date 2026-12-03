"""Price agents in a DAG too wide for exact attribution.

Exact attribution enumerates the DAG's order ideals, the sets of agents
that can run together because every dependency is included. A 30-agent
chain has 31 of them, and 30 agents with no dependencies have 2^30.
`attribute_with_fallback` takes a value function, runs exactly when the
ideal count fits under `max_ideals`, and otherwise returns Owen Monte
Carlo estimates with 95% confidence intervals.

The value function here pays each agent its weight, plus 2.0 when
`a0` and `a1` both run, so the true Shapley values are known. `a0` and
`a1` should each get their weight plus 1.0.
"""

from __future__ import annotations

import harsanyi


def main() -> None:
    chain = [harsanyi.AgentNode("c0")] + [
        harsanyi.AgentNode(f"c{i}", dependencies=[f"c{i - 1}"]) for i in range(1, 30)
    ]
    flat = [harsanyi.AgentNode(f"f{i}") for i in range(30)]
    print(f"30-agent chain ideals: {harsanyi.AttributionEngine(chain).count_ideals_up_to(100_000)}")
    flat_count = harsanyi.AttributionEngine(flat).count_ideals_up_to(100_000)
    print(f"30 independent agents ideals: {'more than 100,000' if flat_count > 100_000 else flat_count}")

    weights = {f"a{i}": float(i + 1) for i in range(8)}

    def value(members: list[str]) -> float:
        bonus = 2.0 if "a0" in members and "a1" in members else 0.0
        return sum(weights[m] for m in members) + bonus

    nodes = [harsanyi.AgentNode(a) for a in weights]
    engine = harsanyi.AttributionEngine.with_max_ideals(nodes, 100)
    print(f"8 independent agents: {engine.count_ideals_up_to(1_000)} ideals, cap {engine.max_ideals}")
    report = engine.attribute_with_fallback(value, strata=20, samples_per_stratum=50, seed=7)
    if isinstance(report, harsanyi.OwenReport):
        print(f"Owen fallback, {report.oracle_evaluations} oracle evaluations")
        for a in ["a0", "a1", "a2"]:
            truth = weights[a] + (1.0 if a in ("a0", "a1") else 0.0)
            print(
                f"  {a}: estimate {report.shapley_estimates[a]:.3f}, 95% CI "
                f"[{report.ci95_lower[a]:.3f}, {report.ci95_upper[a]:.3f}], true {truth:.3f}"
            )
    else:
        print(f"exact: {report.shapley_values}")


if __name__ == "__main__":
    main()
