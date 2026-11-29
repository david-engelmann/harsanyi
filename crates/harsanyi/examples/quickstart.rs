use harsanyi::{AgentNode, AttributionEngine, CoalitionObservation};

fn main() -> Result<(), harsanyi::HarsanyiError> {
    let nodes = vec![
        AgentNode::new("planner", 1.0, vec![])?,
        AgentNode::new("retriever", 2.0, vec!["planner".into()])?,
        AgentNode::new("reranker", 1.5, vec!["retriever".into()])?,
        AgentNode::new("verbose_polisher", 3.5, vec!["reranker".into()])?,
    ];
    let engine = AttributionEngine::new(nodes)?;

    let obs = vec![
        CoalitionObservation::new(vec![], 0.0)?,
        CoalitionObservation::new(vec!["planner".into()], 8.0)?,
        CoalitionObservation::new(vec!["planner".into(), "retriever".into()], 26.0)?,
        CoalitionObservation::new(
            vec!["planner".into(), "retriever".into(), "reranker".into()],
            62.0,
        )?,
        CoalitionObservation::new(
            vec![
                "planner".into(),
                "retriever".into(),
                "reranker".into(),
                "verbose_polisher".into(),
            ],
            62.4,
        )?,
    ];

    let rep = engine.attribute_and_prune(&obs)?;
    println!("Shapley values : {:?}", rep.shapley_values);
    println!("Pruned agents  : {:?}", rep.pruned_ids);
    println!(
        "Net welfare    : {:.2} -> {:.2}",
        rep.full_net_welfare, rep.optimal_net_welfare
    );
    Ok(())
}
