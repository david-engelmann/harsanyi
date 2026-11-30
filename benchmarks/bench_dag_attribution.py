"""Benchmark: 200 multi-agent 8-node DAG pipelines with hidden free-riders & clone bloat.

Compares:
  1. `harsanyi` (Exact DAG Harsanyi/Shapley attribution & ancestor-closed pruning)
  2. Equal Credit + Cost Cutoff (assigns `v(V)/N` credit to every node, keeping `v(V)/N >= c_i`)
  3. Leave-One-Out Ablation (`v(V) - v(sigma(V \\ {i})) >= c_i` — misses redundant clone pairs!)
  4. Unpruned Full Pipeline (executes all 8 agents unconditionally)
"""

from __future__ import annotations

import time

import harsanyi


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def u01(seed: int) -> float:
    return (splitmix64(seed) >> 11) / float(1 << 53)


def eval_pipeline(active: set[str], seed_base: int) -> float:
    if "planner" not in active:
        return 0.0
    val = 8.0 + 4.0 * u01(seed_base + 1)

    # Parallel retrievers: web_a and web_clone are redundant clones; code_search is orthogonal!
    has_web = ("web_a" in active) or ("web_clone" in active)
    both_web = ("web_a" in active) and ("web_clone" in active)
    if has_web:
        val += 24.0 + 6.0 * u01(seed_base + 2)
    if both_web:
        val += 0.35 * u01(seed_base + 3)  # negligible lift from duplicate clone

    has_code = "code_search" in active
    if has_code:
        val += 22.0 + 6.0 * u01(seed_base + 4)

    # Synthesizer unlocks strong synergy when combined with retrievers
    if "synthesizer" in active and (has_web or has_code):
        val += 18.0 + (14.0 if (has_web and has_code) else 0.0) + 4.0 * u01(seed_base + 5)

    # Critic adds real verification lift; `style_rewriter` and `telemetry_summarizer` are pure bloat
    if "critic" in active and "synthesizer" in active:
        val += 13.0 + 3.0 * u01(seed_base + 6)
    if "style_rewriter" in active:
        val += 0.4 * u01(seed_base + 7)
    if "telemetry_summarizer" in active:
        val += 0.2 * u01(seed_base + 8)
    return val


def run_benchmark() -> None:
    t_wall0 = time.perf_counter()
    t_lib = time.perf_counter()
    nodes = [
        harsanyi.AgentNode("planner", cost=1.5),
        harsanyi.AgentNode("web_a", cost=5.5, dependencies=["planner"]),
        harsanyi.AgentNode("web_clone", cost=5.8, dependencies=["planner"]),
        harsanyi.AgentNode("code_search", cost=5.2, dependencies=["planner"]),
        harsanyi.AgentNode("synthesizer", cost=6.0, dependencies=["planner"]),
        harsanyi.AgentNode("critic", cost=4.5, dependencies=["synthesizer"]),
        harsanyi.AgentNode("style_rewriter", cost=6.5, dependencies=["synthesizer"]),
        harsanyi.AgentNode("telemetry_summarizer", cost=5.0, dependencies=["planner"]),
    ]
    lib_s = time.perf_counter() - t_lib
    costs = {n.id: n.cost for n in nodes}
    all_ids = [n.id for n in nodes]

    t_lib = time.perf_counter()
    engine = harsanyi.AttributionEngine(nodes)
    ideals = engine.feasible_coalitions()
    lib_s += time.perf_counter() - t_lib

    n_workloads = 200
    workloads_obs: list[tuple[int, list[harsanyi.CoalitionObservation], dict[frozenset[str], float]]] = []
    for w in range(n_workloads):
        sb = w * 1_000 + 77
        val_map: dict[frozenset[str], float] = {}
        obs_list: list[harsanyi.CoalitionObservation] = []
        for members in ideals:
            v = eval_pipeline(set(members), sb)
            val_map[frozenset(members)] = v
            t_lib = time.perf_counter()
            obs_item = harsanyi.CoalitionObservation(members, v)
            lib_s += time.perf_counter() - t_lib
            obs_list.append(obs_item)
        workloads_obs.append((sb, obs_list, val_map))

    my_net = 0.0
    my_cost = 0.0
    my_gross = 0.0
    for _, obs_list, _ in workloads_obs:
        t_lib = time.perf_counter()
        rep = engine.attribute_and_prune(obs_list)
        lib_s += time.perf_counter() - t_lib
        my_net += rep.optimal_net_welfare
        my_cost += rep.optimal_total_cost
        my_gross += rep.optimal_gross_value
    elapsed_ms = lib_s * 1000.0

    full_net = 0.0
    full_cost = 0.0
    full_gross = 0.0

    eq_net = 0.0
    eq_cost = 0.0
    eq_gross = 0.0

    loo_net = 0.0
    loo_cost = 0.0
    loo_gross = 0.0

    full_key = frozenset(all_ids)
    for _, _, val_map in workloads_obs:
        v_full = val_map[full_key]
        c_full = sum(costs.values())
        full_gross += v_full
        full_cost += c_full
        full_net += v_full - c_full

        # Baseline 2: Equal credit share v(V)/8 >= c_i
        eq_share = v_full / len(all_ids)
        eq_keep = [aid for aid in all_ids if eq_share >= costs[aid]]
        eq_eff = engine.effective_coalition(eq_keep)
        v_eq = val_map[frozenset(eq_eff)]
        c_eq = sum(costs[a] for a in eq_eff)
        eq_gross += v_eq
        eq_cost += c_eq
        eq_net += v_eq - c_eq

        # Baseline 3: Leave-One-Out marginal ablation (drops BOTH web_a AND web_clone because removing
        # only ONE clone appears to lose ~0 value!)
        loo_keep = []
        for aid in all_ids:
            without = [x for x in all_ids if x != aid]
            eff_without = frozenset(engine.effective_coalition(without))
            marg = v_full - val_map[eff_without]
            if marg >= costs[aid]:
                loo_keep.append(aid)
        loo_eff = engine.effective_coalition(loo_keep)
        v_loo = val_map[frozenset(loo_eff)]
        c_loo = sum(costs[a] for a in loo_eff)
        loo_gross += v_loo
        loo_cost += c_loo
        loo_net += v_loo - c_loo

    cost_saved_pct = 100.0 * (1.0 - my_cost / full_cost)
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    print(
        f"harsanyi 8-Agent DAG Attribution & Pruning Benchmark ({n_workloads} workloads, {len(ideals)} ideals/DAG)\n"
        f"Runtime: {elapsed_ms:.2f} ms\n"
        f"Wall time: {wall_ms:.2f} ms (incl. baselines & data generation)\n"
        f"------------------------------------------------------------------------------------\n"
        f"{'Method':<26} {'Avg Gross Val':>14} {'Avg Agent Cost':>16} {'Avg Net Welfare':>18}\n"
        f"------------------------------------------------------------------------------------\n"
        f"{'harsanyi (DAG + Harsanyi)':<26} {my_gross / n_workloads:>14.2f} {my_cost / n_workloads:>16.2f} {my_net / n_workloads:>18.2f}\n"
        f"{'Unpruned Full 8-Agent DAG':<26} {full_gross / n_workloads:>14.2f} {full_cost / n_workloads:>16.2f} {full_net / n_workloads:>18.2f}\n"
        f"{'Equal-Credit Cutoff':<26} {eq_gross / n_workloads:>14.2f} {eq_cost / n_workloads:>16.2f} {eq_net / n_workloads:>18.2f}\n"
        f"{'Leave-One-Out Ablation':<26} {loo_gross / n_workloads:>14.2f} {loo_cost / n_workloads:>16.2f} {loo_net / n_workloads:>18.2f}\n"
        f"------------------------------------------------------------------------------------\n"
        f"Execution cost reduced vs Full DAG: {cost_saved_pct:.2f}%"
    )

    # Phase 2: wide-DAG fallback. A 30-agent antichain has 2^30
    # order ideals, so the exact path is unreachable; the
    # max_ideals guard refuses it and attribute_with_fallback
    # switches to the stratified Owen estimator with CIs.
    wide_nodes = [harsanyi.AgentNode(f"w{i}", cost=1.0) for i in range(30)]
    wide = harsanyi.AttributionEngine(wide_nodes)
    weights = {f"w{i}": 2.0 + 6.0 * u01(777 + i) for i in range(30)}
    synergy_pairs = [(f"w{i}", f"w{i + 1}") for i in range(0, 10, 2)]

    def wide_value(members: list[str]) -> float:
        active = set(members)
        total = sum(weights[m] for m in active)
        total += 15.0 * sum(1 for a, b in synergy_pairs if a in active and b in active)
        return total

    t_fb = time.perf_counter()
    outcome = wide.attribute_with_fallback(
        wide_value, strata=25, samples_per_stratum=40, seed=42
    )
    fb_ms = (time.perf_counter() - t_fb) * 1000.0
    assert isinstance(outcome, harsanyi.OwenReport)
    mean_hw = sum(
        (outcome.ci95_upper[a] - outcome.ci95_lower[a]) / 2.0
        for a in outcome.shapley_estimates
    ) / len(outcome.shapley_estimates)
    print(
        f"Wide 30-agent antichain (2^30 ideals): exact path refused by max_ideals guard; "
        f"Owen fallback used {outcome.oracle_evaluations} oracle evaluations in {fb_ms:.1f} ms, "
        f"mean 95% CI half-width {mean_hw:.3f}"
    )


if __name__ == "__main__":
    run_benchmark()
