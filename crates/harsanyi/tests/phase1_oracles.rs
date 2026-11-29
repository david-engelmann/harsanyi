//! Phase 1 correctness hardening (brief §5, gates G1–G4) for `harsanyi`.
//!
//! Randomized SplitMix64 oracles: the engine's exact dividend-sharing
//! Shapley values are checked against the brute-force permutation
//! definition of the DAG-restricted game on 1,000 random games, the
//! Shapley axioms are verified on random instances, the Monte Carlo
//! estimator is checked for CI coverage of the exact values, and the
//! snapshot `from_bytes` decoder is fuzzed with 10,000 mutations that
//! must never panic.

use harsanyi::{AgentNode, AttributionEngine, CoalitionObservation};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

/// Random DAG on `n` agents: agent `i` may depend on any earlier agent.
fn random_engine(rng: &mut SplitMix64, n: usize) -> AttributionEngine {
    let mut nodes = Vec::new();
    for i in 0..n {
        let mut deps = Vec::new();
        for j in 0..i {
            if rng.unit() < 0.35 {
                deps.push(format!("a{j}"));
            }
        }
        nodes.push(AgentNode::new(format!("a{i}"), rng.range(0.0, 3.0), deps).unwrap());
    }
    AttributionEngine::new(nodes).unwrap()
}

/// Random values on every feasible coalition (order ideal).
fn random_observations(
    rng: &mut SplitMix64,
    engine: &AttributionEngine,
) -> Vec<CoalitionObservation> {
    engine
        .feasible_coalitions()
        .unwrap()
        .into_iter()
        .map(|members| CoalitionObservation::new(members, rng.range(-20.0, 80.0)).unwrap())
        .collect()
}

fn value_of(observations: &[CoalitionObservation], members: &[String]) -> f64 {
    observations
        .iter()
        .find(|o| o.members == members)
        .map(|o| o.value)
        .expect("observation for coalition")
}

/// Brute-force permutation Shapley of the restricted game
/// `w(T) = v(effective_coalition(T))`, enumerating all `n!` orders.
fn brute_force_shapley(
    engine: &AttributionEngine,
    observations: &[CoalitionObservation],
) -> Vec<f64> {
    let n = engine.nodes().len();
    let ids: Vec<String> = engine.nodes().iter().map(|x| x.id.clone()).collect();
    let mut phi = vec![0.0; n];
    let mut perm: Vec<usize> = (0..n).collect();
    let mut count = 0.0;
    loop {
        count += 1.0;
        let mut prefix: Vec<String> = Vec::new();
        let mut prev = value_of(observations, &engine.effective_coalition(&prefix).unwrap());
        for &i in &perm {
            prefix.push(ids[i].clone());
            let cur = value_of(observations, &engine.effective_coalition(&prefix).unwrap());
            phi[i] += cur - prev;
            prev = cur;
        }
        if !next_permutation(&mut perm) {
            break;
        }
    }
    for v in &mut phi {
        *v /= count;
    }
    phi
}

fn next_permutation(p: &mut [usize]) -> bool {
    let n = p.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 2;
    loop {
        if p[i] < p[i + 1] {
            let mut j = n - 1;
            while p[j] <= p[i] {
                j -= 1;
            }
            p.swap(i, j);
            p[i + 1..].reverse();
            return true;
        }
        if i == 0 {
            return false;
        }
        i -= 1;
    }
}

#[test]
fn oracle_permutation_shapley_matches_engine_on_1000_random_games() {
    let mut rng = SplitMix64(0xAE11_0001);
    for game in 0..1_000 {
        let n = 2 + rng.below(5); // 2..=6 agents, n! <= 720
        let engine = random_engine(&mut rng, n);
        let observations = random_observations(&mut rng, &engine);
        let report = engine.attribute_and_prune(&observations).unwrap();
        let oracle = brute_force_shapley(&engine, &observations);
        for (i, node) in engine.nodes().iter().enumerate() {
            let exact = report.shapley_values[&node.id];
            assert!(
                (exact - oracle[i]).abs() <= 1e-9,
                "game {game} agent {}: engine {exact} vs permutation oracle {}",
                node.id,
                oracle[i]
            );
        }
    }
}

#[test]
fn shapley_axioms_on_random_games() {
    let mut rng = SplitMix64(0xAE11_0002);
    for _ in 0..200 {
        let n = 3 + rng.below(4);
        let engine = random_engine(&mut rng, n);
        let observations = random_observations(&mut rng, &engine);
        let report = engine.attribute_and_prune(&observations).unwrap();
        let ideals = engine.feasible_coalitions().unwrap();
        let v_full = value_of(&observations, ideals.last().unwrap());
        let v_empty = value_of(&observations, &[]);
        let total: f64 = report.shapley_values.values().sum();
        assert!(
            (total - (v_full - v_empty)).abs() <= 1e-9,
            "efficiency: sum phi {total} != v(V)-v(empty) {}",
            v_full - v_empty
        );
        // Additivity: phi(v + w) = phi(v) + phi(w) componentwise.
        let obs2 = random_observations(&mut rng, &engine);
        let summed: Vec<CoalitionObservation> = observations
            .iter()
            .zip(obs2.iter())
            .map(|(a, b)| CoalitionObservation::new(a.members.clone(), a.value + b.value).unwrap())
            .collect();
        let r1 = engine.attribute_and_prune(&observations).unwrap();
        let r2 = engine.attribute_and_prune(&obs2).unwrap();
        let r12 = engine.attribute_and_prune(&summed).unwrap();
        for node in engine.nodes() {
            let lhs = r12.shapley_values[&node.id];
            let rhs = r1.shapley_values[&node.id] + r2.shapley_values[&node.id];
            assert!((lhs - rhs).abs() <= 1e-8, "additivity for {}", node.id);
        }
    }
}

#[test]
fn dummy_and_symmetric_agents_on_constructed_games() {
    // `dummy` never changes any coalition value; `x` and `y` are interchangeable.
    let nodes = vec![
        AgentNode::new("root", 1.0, vec![]).unwrap(),
        AgentNode::new("x", 1.0, vec!["root".into()]).unwrap(),
        AgentNode::new("y", 1.0, vec!["root".into()]).unwrap(),
        AgentNode::new("dummy", 5.0, vec!["x".into()]).unwrap(),
    ];
    let engine = AttributionEngine::new(nodes).unwrap();
    let mut observations = Vec::new();
    for c in engine.feasible_coalitions().unwrap() {
        let base: f64 = if c.contains(&"root".to_string()) {
            10.0
        } else {
            0.0
        };
        let nx = c.iter().filter(|m| *m == "x" || *m == "y").count();
        observations.push(
            CoalitionObservation::new(
                c,
                base + 7.0 * (nx as f64) + if nx == 2 { 4.0 } else { 0.0 },
            )
            .unwrap(),
        );
    }
    let report = engine.attribute_and_prune(&observations).unwrap();
    assert!(
        report.shapley_values["dummy"].abs() <= 1e-12,
        "dummy must get 0"
    );
    assert!(
        (report.shapley_values["x"] - report.shapley_values["y"]).abs() <= 1e-12,
        "symmetric agents must tie"
    );
    assert!(report
        .marginal_deadweight_ids
        .contains(&"dummy".to_string()));
}

#[test]
fn monte_carlo_covers_exact_within_reported_standard_errors() {
    let mut rng = SplitMix64(0xAE11_0003);
    let engine = random_engine(&mut rng, 6);
    let observations = random_observations(&mut rng, &engine);
    let exact = engine.attribute_and_prune(&observations).unwrap();
    let mc = engine
        .estimate_shapley_mc(&observations, 20_000, 42)
        .unwrap();
    assert_eq!(mc.permutations_evaluated, 20_000);
    for node in engine.nodes() {
        let est = mc.shapley_estimates[&node.id];
        let se = mc.standard_errors[&node.id];
        let truth = exact.shapley_values[&node.id];
        assert!(
            (est - truth).abs() <= 5.0 * se + 1e-9,
            "{}: estimate {est} vs exact {truth} (se {se})",
            node.id
        );
    }
}

#[test]
fn from_bytes_mutation_fuzz_never_panics() {
    let mut rng = SplitMix64(0xAE11_0004);
    let engine = random_engine(&mut rng, 5);
    let original = engine.to_bytes();
    let restored = AttributionEngine::from_bytes(&original).unwrap();
    assert_eq!(restored.nodes().len(), 5);
    for _ in 0..10_000 {
        let mut mutated = original.clone();
        match rng.below(3) {
            0 => {
                let pos = rng.below(mutated.len());
                mutated[pos] ^= 1u8 << rng.below(8);
            }
            1 => {
                let cut = rng.below(mutated.len());
                mutated.truncate(cut);
            }
            _ => {
                let pos = rng.below(mutated.len());
                mutated[pos] = rng.next_u64() as u8;
            }
        }
        // Must return Ok or Err; a panic here fails the test.
        let _ = AttributionEngine::from_bytes(&mutated);
    }
    // Garbage inputs of every length are handled.
    for len in 0..64 {
        let junk: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let _ = AttributionEngine::from_bytes(&junk);
    }
}

#[test]
fn validation_errors_are_structured() {
    assert!(AttributionEngine::new(vec![]).is_err());
    assert!(AttributionEngine::new(vec![
        AgentNode::new("a", 1.0, vec![]).unwrap(),
        AgentNode::new("a", 1.0, vec![]).unwrap(),
    ])
    .is_err());
    assert!(
        AttributionEngine::new(vec![AgentNode::new("a", 1.0, vec!["ghost".into()]).unwrap()])
            .is_err()
    );
    assert!(AttributionEngine::new(vec![
        AgentNode::new("a", 1.0, vec!["b".into()]).unwrap(),
        AgentNode::new("b", 1.0, vec!["a".into()]).unwrap(),
    ])
    .is_err());
    let too_many: Vec<AgentNode> = (0..64)
        .map(|i| AgentNode::new(format!("n{i}"), 0.0, vec![]).unwrap())
        .collect();
    assert!(AttributionEngine::new(too_many).is_err());
    assert!(AgentNode::new("a", f64::NAN, vec![]).is_err());
    assert!(CoalitionObservation::new(vec![], f64::INFINITY).is_err());
}

#[test]
fn observation_coverage_errors_are_reported() {
    let engine = AttributionEngine::new(vec![
        AgentNode::new("a", 0.0, vec![]).unwrap(),
        AgentNode::new("b", 0.0, vec!["a".into()]).unwrap(),
    ])
    .unwrap();
    // Missing the {a,b} observation.
    let partial = vec![
        CoalitionObservation::new(vec![], 0.0).unwrap(),
        CoalitionObservation::new(vec!["a".into()], 1.0).unwrap(),
    ];
    assert!(engine.attribute_and_prune(&partial).is_err());
    // Non-ancestor-closed observation {b} alone.
    let not_closed = vec![
        CoalitionObservation::new(vec![], 0.0).unwrap(),
        CoalitionObservation::new(vec!["a".into()], 1.0).unwrap(),
        CoalitionObservation::new(vec!["b".into()], 1.0).unwrap(),
        CoalitionObservation::new(vec!["a".into(), "b".into()], 2.0).unwrap(),
    ];
    assert!(engine.attribute_and_prune(&not_closed).is_err());
    // Duplicate observation.
    let dup = vec![
        CoalitionObservation::new(vec![], 0.0).unwrap(),
        CoalitionObservation::new(vec![], 1.0).unwrap(),
        CoalitionObservation::new(vec!["a".into()], 1.0).unwrap(),
        CoalitionObservation::new(vec!["a".into(), "b".into()], 2.0).unwrap(),
    ];
    assert!(engine.attribute_and_prune(&dup).is_err());
    // Zero permutations rejected.
    let full = vec![
        CoalitionObservation::new(vec![], 0.0).unwrap(),
        CoalitionObservation::new(vec!["a".into()], 1.0).unwrap(),
        CoalitionObservation::new(vec!["a".into(), "b".into()], 2.0).unwrap(),
    ];
    assert!(engine.estimate_shapley_mc(&full, 0, 1).is_err());
}

#[test]
fn feasible_coalition_counts_chain_and_antichain() {
    let chain: Vec<AgentNode> = (0..5)
        .map(|i| {
            AgentNode::new(
                format!("c{i}"),
                0.0,
                if i == 0 {
                    vec![]
                } else {
                    vec![format!("c{}", i - 1)]
                },
            )
            .unwrap()
        })
        .collect();
    let engine = AttributionEngine::new(chain).unwrap();
    assert_eq!(engine.feasible_coalitions().unwrap().len(), 6);
    let flat: Vec<AgentNode> = (0..5)
        .map(|i| AgentNode::new(format!("f{i}"), 0.0, vec![]).unwrap())
        .collect();
    let engine = AttributionEngine::new(flat).unwrap();
    assert_eq!(engine.feasible_coalitions().unwrap().len(), 32);
}

#[test]
fn snapshot_roundtrip_preserves_engine() {
    let mut rng = SplitMix64(0xAE11_0005);
    for _ in 0..50 {
        let n = 2 + rng.below(6);
        let engine = random_engine(&mut rng, n);
        let restored = AttributionEngine::from_bytes(&engine.to_bytes()).unwrap();
        assert_eq!(
            restored.feasible_coalitions().unwrap(),
            engine.feasible_coalitions().unwrap()
        );
        assert_eq!(restored.to_bytes(), engine.to_bytes());
    }
}

#[test]
fn karma_shares_sum_to_one_when_positive_value_exists() {
    let mut rng = SplitMix64(0xAE11_0006);
    for _ in 0..100 {
        let engine = random_engine(&mut rng, 4);
        let mut observations = random_observations(&mut rng, &engine);
        // Force a strictly increasing game so positive Shapley mass exists.
        for obs in &mut observations {
            obs.value = 10.0 * (obs.members.len() as f64) + rng.range(0.0, 1.0);
        }
        let report = engine.attribute_and_prune(&observations).unwrap();
        let total: f64 = report.karma_shares.values().sum();
        assert!((total - 1.0).abs() <= 1e-9, "karma shares sum {total}");
        assert!(report.optimal_net_welfare >= report.full_net_welfare - 1e-9);
    }
}
