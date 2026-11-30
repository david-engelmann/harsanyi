//! Phase 2 v0.4.0 upgrade oracles for `harsanyi`: the `max_ideals`
//! exact-path guard and the stratified Owen Monte Carlo fallback
//! with confidence intervals.
//!
//! The guard is checked on the two shapes that separate ideal
//! count from node count (a 30-node chain has 31 ideals and runs
//! exactly; a 30-node antichain has 2^30 and must refuse fast).
//! The Owen estimator is checked against the exact solver on
//! random games, against symmetry on a wide antichain where the
//! exact path is unreachable, and for CI coverage across seeds.

use harsanyi::{
    AgentNode, AttributionEngine, AttributionOutcome, CoalitionObservation, HarsanyiError,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

fn chain(n: usize) -> AttributionEngine {
    let nodes: Vec<AgentNode> = (0..n)
        .map(|i| {
            let deps = if i == 0 {
                vec![]
            } else {
                vec![format!("a{}", i - 1)]
            };
            AgentNode::new(format!("a{i}"), 1.0, deps).unwrap()
        })
        .collect();
    AttributionEngine::new(nodes).unwrap()
}

fn antichain(n: usize) -> AttributionEngine {
    let nodes: Vec<AgentNode> = (0..n)
        .map(|i| AgentNode::new(format!("a{i}"), 1.0, vec![]).unwrap())
        .collect();
    AttributionEngine::new(nodes).unwrap()
}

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

#[test]
fn ideal_count_matches_enumeration_and_saturates() {
    let mut rng = SplitMix64(0xAE25_0001);
    for _ in 0..40 {
        let engine = random_engine(&mut rng, 9);
        let exact = engine.feasible_coalitions().unwrap().len() as u64;
        assert_eq!(engine.count_ideals_up_to(u64::MAX), exact);
        assert_eq!(engine.count_ideals_up_to(exact), exact);
        if exact > 1 {
            assert_eq!(engine.count_ideals_up_to(exact - 1), exact);
            assert_eq!(engine.count_ideals_up_to(3), 4.min(exact));
        }
    }
    assert_eq!(chain(30).count_ideals_up_to(u64::MAX), 31);
    assert_eq!(antichain(30).count_ideals_up_to(1000), 1001);
}

#[test]
fn max_ideals_guard_separates_chain_from_antichain() {
    // 30-node chain: 31 ideals, exact path wide open at n = 30.
    let ch = chain(30);
    assert_eq!(ch.feasible_coalitions().unwrap().len(), 31);
    // 30-node antichain: 2^30 ideals, the guard refuses fast and
    // the exact entry points surface TooManyIdeals, not a hang.
    let ac = antichain(30);
    let err = ac.feasible_coalitions().unwrap_err();
    assert_eq!(
        err,
        HarsanyiError::TooManyIdeals {
            limit: harsanyi::DEFAULT_MAX_IDEALS
        }
    );
    // A custom small cap refuses even a modest lattice.
    let nodes: Vec<AgentNode> = (0..10)
        .map(|i| AgentNode::new(format!("a{i}"), 1.0, vec![]).unwrap())
        .collect();
    let capped = AttributionEngine::with_max_ideals(nodes, 100).unwrap();
    assert_eq!(capped.max_ideals(), 100);
    assert!(matches!(
        capped.feasible_coalitions(),
        Err(HarsanyiError::TooManyIdeals { limit: 100 })
    ));
    assert_eq!(
        AttributionEngine::new(vec![
            AgentNode::new("solo".to_string(), 0.0, vec![]).unwrap()
        ])
        .unwrap()
        .max_ideals(),
        harsanyi::DEFAULT_MAX_IDEALS
    );
}

#[test]
fn owen_matches_exact_on_random_games() {
    let mut rng = SplitMix64(0xAE25_0002);
    for case in 0..12 {
        let engine = random_engine(&mut rng, 8);
        let observations: Vec<CoalitionObservation> = engine
            .feasible_coalitions()
            .unwrap()
            .into_iter()
            .map(|members| CoalitionObservation::new(members, rng.range(-20.0, 80.0)).unwrap())
            .collect();
        let exact = engine.attribute_and_prune(&observations).unwrap();
        let oracle = |members: &[String]| -> f64 {
            observations
                .iter()
                .find(|o| o.members == members)
                .map(|o| o.value)
                .unwrap_or(0.0)
        };
        let est = engine
            .estimate_shapley_owen(&oracle, 25, 60, 0xAE25_0002 + case)
            .unwrap();
        let mut sum_est = 0.0;
        for (id, phi) in &exact.shapley_values {
            let e = est.shapley_estimates[id];
            let se = est.standard_errors[id];
            sum_est += e;
            assert!(
                (e - phi).abs() <= 4.0 * se + 1.5,
                "case {case} agent {id}: estimate {e} vs exact {phi} (se {se})"
            );
            assert!(est.ci95_lower[id] <= e && e <= est.ci95_upper[id]);
        }
        let total = exact.full_gross_value
            - observations
                .iter()
                .find(|o| o.members.is_empty())
                .map(|o| o.value)
                .unwrap_or(0.0);
        assert!(
            (sum_est - total).abs() <= 6.0,
            "case {case}: efficiency {sum_est} vs {total}"
        );
    }
}

#[test]
fn fallback_routes_by_ideal_count_and_uses_symmetry() {
    // Small game: the fallback takes the exact branch and agrees
    // with attribute_and_prune bit for bit.
    let mut rng = SplitMix64(0xAE25_0003);
    let engine = random_engine(&mut rng, 7);
    let observations: Vec<CoalitionObservation> = engine
        .feasible_coalitions()
        .unwrap()
        .into_iter()
        .map(|members| CoalitionObservation::new(members, rng.range(0.0, 50.0)).unwrap())
        .collect();
    let oracle = |members: &[String]| -> f64 {
        observations
            .iter()
            .find(|o| o.members == members)
            .map(|o| o.value)
            .unwrap_or(0.0)
    };
    match engine.attribute_with_fallback(&oracle, 10, 10, 7).unwrap() {
        AttributionOutcome::Exact(rep) => {
            let direct = engine.attribute_and_prune(&observations).unwrap();
            assert_eq!(rep.shapley_values, direct.shapley_values);
        }
        AttributionOutcome::Estimated(_) => panic!("small game must take the exact branch"),
    }

    // Wide antichain with a symmetric oracle v(S) = |S|^2: every
    // agent's Shapley value is (30^2 - 0) / 30 = 30 exactly, and
    // only the Owen branch can run.
    let ac = antichain(30);
    let sym = |members: &[String]| -> f64 {
        let k = members.len() as f64;
        k * k
    };
    match ac.attribute_with_fallback(&sym, 25, 40, 99).unwrap() {
        AttributionOutcome::Estimated(rep) => {
            assert_eq!(rep.shapley_estimates.len(), 30);
            for (id, e) in &rep.shapley_estimates {
                assert!(
                    (e - 30.0).abs() <= 4.0 * rep.standard_errors[id] + 1.0,
                    "agent {id}: estimate {e} vs symmetric truth 30"
                );
            }
        }
        AttributionOutcome::Exact(_) => panic!("2^30 ideals must take the Owen branch"),
    }
}

#[test]
fn owen_ci_coverage_and_param_validation() {
    let mut rng = SplitMix64(0xAE25_0004);
    let engine = random_engine(&mut rng, 6);
    let observations: Vec<CoalitionObservation> = engine
        .feasible_coalitions()
        .unwrap()
        .into_iter()
        .map(|members| CoalitionObservation::new(members, rng.range(-10.0, 40.0)).unwrap())
        .collect();
    let exact = engine.attribute_and_prune(&observations).unwrap();
    let oracle = |members: &[String]| -> f64 {
        observations
            .iter()
            .find(|o| o.members == members)
            .map(|o| o.value)
            .unwrap_or(0.0)
    };
    let mut covered = 0usize;
    let mut total = 0usize;
    for seed in 0..60u64 {
        let rep = engine
            .estimate_shapley_owen(&oracle, 20, 40, 0xC0DE + seed)
            .unwrap();
        for (id, phi) in &exact.shapley_values {
            total += 1;
            if rep.ci95_lower[id] <= *phi && *phi <= rep.ci95_upper[id] {
                covered += 1;
            }
        }
    }
    let rate = covered as f64 / total as f64;
    assert!(rate >= 0.85, "CI coverage {rate} over {total} intervals");

    assert!(matches!(
        engine.estimate_shapley_owen(&oracle, 0, 10, 1),
        Err(HarsanyiError::InvalidOwenParams { .. })
    ));
    assert!(matches!(
        engine.estimate_shapley_owen(&oracle, 10, 1, 1),
        Err(HarsanyiError::InvalidOwenParams { .. })
    ));
    let nan_oracle = |_: &[String]| -> f64 { f64::NAN };
    assert!(matches!(
        engine.estimate_shapley_owen(&nan_oracle, 2, 2, 1),
        Err(HarsanyiError::InvalidCoalitionValue(_))
    ));
}
