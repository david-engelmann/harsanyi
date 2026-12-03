# How harsanyi works, with numbers

This page works two attributions by hand. The first is the README's four-agent chain. The second is the DAG from [`examples/monte_carlo.py`](../examples/monte_carlo.py), where two retrievers overlap. The Python block at the end of the page prints each result, and its second half redoes the DAG's dividends in plain Python and compares them with the engine. The code is in [`crates/harsanyi/src/lib.rs`](../crates/harsanyi/src/lib.rs).

## The rule

A set of agents can run only if every member's dependencies are also in the set. For every runnable set S, its dividend is its observed value minus the dividends of all runnable sets strictly inside it. Each dividend is split equally among the members of its set, and an agent's Shapley value is the sum of its shares. The dividends add up to the full pipeline's value, so the Shapley values do too.

## A four-agent chain

`planner` feeds `retriever`, which feeds `reranker`, which feeds `verbose_polisher`. In a chain the only runnable sets are the prefixes.

| Runnable set | Value | Dividend | Share per member |
| :--- | ---: | ---: | ---: |
| planner | 8.0 | 8.0 | 8.0 |
| + retriever | 26.0 | 26.0 - 8.0 = 18.0 | 9.0 |
| + reranker | 62.0 | 62.0 - 26.0 = 36.0 | 12.0 |
| + verbose_polisher | 62.4 | 62.4 - 62.0 = 0.4 | 0.1 |

Adding up the shares gives the Shapley values.

- `planner` gets 8.0 + 9.0 + 12.0 + 0.1 = 29.1
- `retriever` gets 9.0 + 12.0 + 0.1 = 21.1
- `reranker` gets 12.0 + 0.1 = 12.1
- `verbose_polisher` gets 0.1

They sum to 62.4, the full chain's value. `planner` earns more than the 8.0 it adds alone because nothing downstream runs without it.

Pruning compares value minus cost over the runnable sets. The costs are 1.0, 2.0, 1.5 and 3.5. The full chain nets 62.4 - 8.0 = 54.4. Dropping `verbose_polisher` nets 62.0 - 4.5 = 57.5, which is the best of the five prefixes. So `verbose_polisher` is in `pruned_ids`.

## Two overlapping retrievers

In the second DAG, `planner` feeds `retriever_a` and `retriever_b`, and `formatter` needs `retriever_a`. The planner is worth 10, each retriever 12, the formatter 6, and the two retrievers together are worth 8 less than apart because they return overlapping results. Seven sets can run, including the empty set.

| Runnable set | Value | Dividend |
| :--- | ---: | ---: |
| planner | 10 | 10 |
| planner, retriever_a | 22 | 22 - 10 = 12 |
| planner, retriever_b | 22 | 22 - 10 = 12 |
| planner, retriever_a, retriever_b | 26 | 26 - 10 - 12 - 12 = -8 |
| planner, retriever_a, formatter | 28 | 28 - 10 - 12 = 6 |
| all four | 32 | 32 - 32 = 0 |

The last row is 32 minus the sum of the five dividends above it, which is 10 + 12 + 12 - 8 + 6 = 32, so the dividend is 0.

Splitting each dividend among its members gives the Shapley values.

- `planner` gets 10 + 12/2 + 12/2 - 8/3 + 6/3 = 21.333
- `retriever_a` gets 12/2 - 8/3 + 6/3 = 5.333
- `retriever_b` gets 12/2 - 8/3 = 3.333
- `formatter` gets 6/3 = 2.000

The overlap's -8 is shared by the planner and both retrievers. `retriever_b` ends lower than `retriever_a` because it earns no share of the formatter's dividend. These are the exact values that `examples/monte_carlo.py` compares with its sampled estimates.

## Check it yourself

With the environment from the README's [Python build](../README.md#python-build-from-a-clone) active, this block prints each result above.

```python
import harsanyi

nodes = [
    harsanyi.AgentNode("planner", cost=1.0),
    harsanyi.AgentNode("retriever", cost=2.0, dependencies=["planner"]),
    harsanyi.AgentNode("reranker", cost=1.5, dependencies=["retriever"]),
    harsanyi.AgentNode("verbose_polisher", cost=3.5, dependencies=["reranker"]),
]
engine = harsanyi.AttributionEngine(nodes)
values = {0: 0.0, 1: 8.0, 2: 26.0, 3: 62.0, 4: 62.4}
order = [n.id for n in nodes]
obs = [harsanyi.CoalitionObservation(order[:k], v) for k, v in values.items()]
rep = engine.attribute_and_prune(obs)
print({k: round(v, 2) for k, v in rep.shapley_values.items()})
print(f"sum {sum(rep.shapley_values.values()):.2f}, keep {rep.optimal_coalition}")
print(f"net {rep.full_gross_value:.1f} - {rep.full_total_cost:.1f} = {rep.full_net_welfare:.1f}")
print(f"net {rep.optimal_gross_value:.1f} - {rep.optimal_total_cost:.1f} = {rep.optimal_net_welfare:.1f}")


def value(members: list[str]) -> float:
    s = set(members)
    v = 10.0 * ("planner" in s) + 12.0 * ("retriever_a" in s) + 12.0 * ("retriever_b" in s)
    v -= 8.0 * ("retriever_a" in s and "retriever_b" in s)
    return v + 6.0 * ("formatter" in s)


dag = harsanyi.AttributionEngine([
    harsanyi.AgentNode("planner", cost=1.0),
    harsanyi.AgentNode("retriever_a", cost=2.5, dependencies=["planner"]),
    harsanyi.AgentNode("retriever_b", cost=2.5, dependencies=["planner"]),
    harsanyi.AgentNode("formatter", cost=1.0, dependencies=["retriever_a"]),
])
sets = sorted((frozenset(c) for c in dag.feasible_coalitions()), key=len)
dividend: dict[frozenset[str], float] = {}
for s in sets:
    dividend[s] = value(list(s)) - sum(d for t, d in dividend.items() if t < s)
    if s:
        print(f"  {'+'.join(sorted(s)):<42} value {value(list(s)):4.0f}  dividend {dividend[s]:4.0f}")
exact = dag.attribute_and_prune([harsanyi.CoalitionObservation(list(s), value(list(s))) for s in sets])
for agent in ["planner", "retriever_a", "retriever_b", "formatter"]:
    by_hand = sum(d / len(s) for s, d in dividend.items() if agent in s)
    print(f"  {agent:<12} by hand {by_hand:6.3f}  engine {exact.shapley_values[agent]:6.3f}")
```

Output:

```text
{'planner': 29.1, 'reranker': 12.1, 'retriever': 21.1, 'verbose_polisher': 0.1}
sum 62.40, keep ['planner', 'retriever', 'reranker']
net 62.4 - 8.0 = 54.4
net 62.0 - 4.5 = 57.5
  planner                                    value   10  dividend   10
  planner+retriever_a                        value   22  dividend   12
  planner+retriever_b                        value   22  dividend   12
  planner+retriever_a+retriever_b            value   26  dividend   -8
  formatter+planner+retriever_a              value   28  dividend    6
  formatter+planner+retriever_a+retriever_b  value   32  dividend    0
  planner      by hand 21.333  engine 21.333
  retriever_a  by hand  5.333  engine  5.333
  retriever_b  by hand  3.333  engine  3.333
  formatter    by hand  2.000  engine  2.000
```
