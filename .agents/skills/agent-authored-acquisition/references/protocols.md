# Acquisition Protocols

## Adopted default: single-model v3

`autonomous-core-hours-mae-v3` keeps the v1 coverage/cost-guided full-pool
acquisition, response contract, and one review. It removes the auxiliary model
and initial validation panel. Feedback consists of previous-main-checkpoint
residuals on newly revealed labels, selected-batch regional support and outcomes,
and prior hypotheses. The initial round and rounds without new valid labels
have unavailable errors. No auxiliary fields, zero-filled errors, population
accuracy claims, or cross-batch improvement claims are allowed. Read the
[v3 guide](../../../../docs/intelligent-sampling-v3.md) for preparation and audit.
Explicit v1 protocols retain their original auxiliary-panel recipe. They are not the default for new tasks.

## Intelligent sampling

The matched suite compares five literature baselines with intelligent sampling. Intelligent defaults to `autonomous-core-hours-mae-v3` with `guidance="coverage-cost-guided-v1"` and both feedback/review true.

Its initial proposal combines coverage gaps, pool sparsity, and expected cost:
`(0.5*sampled_novelty+0.5*(1-pool_local_density))/max(1,c/median_pool(c))`,
where c is product_count×mean_product_atom_count. The controller writes a complete legal expression, median context, reference batch, and expected core-hours to acquisition-guidance.json. Calibration uses revealed timings only.

Initially prefer the reference or justify an adjustment. Subsequently retain effective rules or use feedback to adjust weights, cost sensitivity, region terms, or uncertainty. Explain coverage and benefit-per-core-hour tradeoffs when departing from the reference/previous rule. Do not default back to pure maximum uncertainty or change effective rules merely to produce a new formula.

Use main-model pre-update residuals on newly revealed labels, previous hypotheses, and selected-batch regional support counts. V3 has no fixed auxiliary-panel feedback. At most one scientific review compares actual/reference proposals by novelty, sparsity, expected core-hours, coverage, and selection overlap. The reference is guidance, not mandatory weights or an override of agent ranking. Performance evaluation is not a round input; unknown labels, future costs, and GT metrics remain isolated.

The objective is to outperform all five static baselines at all preset core-hour budgets. Report incomplete paired coverage or unmet objectives honestly; batch diagnostics do not prove MAE improvement. See the [matched-experiment guide](../../../../docs/mae-intelligent-sampling.md) and [cost_guidance.py](../../../../packages/tricycle-sampling/src/tricycle_sampling/replay/cost_guidance.py). The autonomy below still applies: this guidance adds a starting proposal/departure explanation without changing safe DSL, evidence, or bounded correction.

## Core-hour objective: explicitly selected by the experiment

The objective is **minimize independent ground-truth evaluation-pool MAE at a given cumulative proxy-computation core-hour budget**. Configure `decision_protocol.name = "autonomous-core-hours-mae-v3"` and preset `evaluation_budgets_core_hours`; the interface objective is `minimize-ground-truth-mae-at-core-hour-budget`. Batch count is execution granularity, not the optimization budget or primary evaluation axis.

- Review consumed core-hours, evaluation nodes, remaining budget, and candidate estimates. Explain resource tradeoffs, while retaining freedom over the complete ranking without mandatory penalties, novelty terms, weights, or diversity quotas.
- Calibrate `candidate.estimated_core_hours` only from selected-pair timings and prior structural workload. `cost_expression` uses that field or `context.core_hour_budget.calibration.core_hours_per_proxy_unit` and returns core-hours. Uncalibrated structural proxies are not core-hours.
- GT labels, global/regional errors, trends, and threshold hits never enter agent input, training, or control branches. Pre-update residuals on sampled proxy labels are allowed but do not establish GT benefit; auxiliary validation belongs only to explicitly selected v1 protocols.
- Retain is allowed. Inspect tied-score counts, cutoff ties, ID-order effects, batch structural coverage, and estimated cost. These are diagnostics, not new scientific priors. Missing failure evidence does not establish efficiency.
- Main comparisons use the latest budget-eligible completed checkpoint at equal core-hour budgets with observed coverage for all matched seeds. Do not select the lowest historical MAE, interpolate, extrapolate, or adapt rules from GT. Record training/agent overhead separately.
- Evaluation nodes do not guarantee hard spending limits under unknown actual runtimes. Over-budget checkpoints are excluded at that node. Preserve configured main-model training epochs and the selected feedback protocol; v3 uses no auxiliary model.

See the [core-hour experiment guide](../../../../docs/mae-intelligent-sampling.md). Core-hour and sample-count protocols share safe DSL, evidence, seven-field responses, and correction boundaries; the selected protocol defines the budget objective.

## Autonomous MAE with a sample-count budget

For explicitly requested sample-count-budget experiments, `decision_protocol.name = "autonomous-mae-v1"` uses `tricycle.agent-acquisition/v2` and a model-written full acquisition rule. Existing trajectories are not migrated automatically. This protocol requires neither particular features nor a new formula every round; v1 feature constraints apply only to the generic v1 context above.

Both protocols require complete evidence, actual RDKit structures, safe numerical DSL, full-pool evaluation, finite scores, positive costs, and terminal-calculation/download barriers.

- Minimize generalization MAE within the sampling budget. Costs record/manage budget; the controller does not force a cost penalty.
- Choose `retain`, `adjust`, or `replace`. Retain preserves the previous expression/cost_expression byte-for-byte and is invalid for the first decision. Select or discard available signals with evidence; do not change formulas for novelty alone.
- Return expression, cost_expression, rationale, author_notes, decision_action, hypothesis, expected_effect. Hypotheses/effects should be testable in later rounds. Difficult-sample residuals are not proven generalization gains.
- The controller generates available features from real structures/revealed labels; do not invent unencoded chemical priors. Comparable auxiliary validation uses the experiment's fixed initial labeled-pair panel and always excludes it from auxiliary training. Main training still uses all revealed labels, so auxiliary errors are not main-model holdout errors. Record panel size without claiming global representativeness.
- Feedback additionally supplies fixed-panel changes, previous hypothesis, previous-main-checkpoint pre-update residuals on newly revealed labels, grouped errors, and support counts. It reads no unsampled labels/costs or final GT.
- Review first validates the proposal over the complete pool, then supplies batch features, regional concentration, overlap with the previous rule, and representative-route RDKit similarity. Permit at most one scientific review and either retain or revise; no mandatory diversity prior.
- Reject constant scores when selection choices remain. If budget selects every remaining candidate, validate evidence and record `decision_source = "controller-all-remaining"` directly, without a model call or a claim of agent ranking.
- `max_decision_attempts` defaults to three including the first. Each review-enabled attempt permits at most proposal/review calls. Preserve raw proposals, reviews, errors, and final responses.
- Preparation binds current sampling implementation/worker-input integrity in experiment records. Inspect implementation changes before continuation; do not silently continue old experiments or preserve historical controller source copies.

See [MAE experiments](../../../../docs/mae-intelligent-sampling.md) for parallel execution/recovery.
