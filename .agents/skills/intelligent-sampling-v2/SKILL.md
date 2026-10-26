---
name: intelligent-sampling-v2
description: Operate complete-pool v2 gain-per-cost trajectories with a fixed batch-size hyperparameter, trusted pair costs, DPA feedback and isolated GT evaluation.
---

# Intelligent sampling v2

Use the [v2 operating guide](../../../docs/intelligent-sampling-v2.md) and
[policy example](../../../configs/intelligent-sampling-v2.example.toml).
The objective is a lower cost–MAE trajectory. Continue until all sampling pairs
have been attempted; target, efficiency and cost landmarks do not stop or pause
sampling. Actual execution failures require recovery, never fabricated completion.
Set `batch_size` once in the frozen policy. Every acquisition must select exactly
`min(batch_size, remaining_candidates)` distinct input substrate pairs; only the
final remainder may be smaller. Calibration, gain landmarks and search time limits
cannot shrink the batch. Retired `batch_sizes` and `max_unreliable_batch` fields are
rejected; use a new experiment identity instead of rewriting an old run's policy.

For local evidence operations use `tricycle-agent intelligent-sampling-v2`
with `init`, `decide`, `reveal-costs`, `observe`, `recover-update` or `status`.
These operations have no remote side effects. Settle every selected pair and
itemized overhead exactly once before another decision. Keep source, method,
policy and input bindings immutable. Agent text cannot override the controller.

For historical experiments use `python -m tricycle_sampling.v2.campaign`:
prepare an explicit request and policy locally, inspect all five initial workers,
then use `watch --live --allow-submit` only within user submission authorization.
All seeds and later rounds share one job group. Preserve the reference SAR
backend, environment and initial sampling sets unless their change is authorized.
New preparation freezes the packaged SAR sampling training profile; optional
request `training` overrides follow the [SAR recipe contract](../../../packages/tricycle-sar/README.md#rxnresid-fixed-five-fold-profile-and-hyperparameter-trials).
Inspect `training` and `reference_training` before comparing with an older reference.
Continue existing runs with their frozen recipe and their own checkpoints.
Use the generated service specification for persistent authorized continuation.
Inspect receipt and remote status before retrying any uncertain submission.

Costs come from the additional all-input `requested-pair-costs.csv`, already
including failures/retries and input-pair deduplication. Trust reported numeric
costs regardless of completeness annotations. Do not read unsampled actual costs
or success labels into selection. Charge monitor labels and initial training at
the start; record SAR CPU/GPU occupancy and decision CPU separately. Without
fixed conversions, optimize CPU and do not claim all-resource optimality.

DPA is the current calculation-label source. Feedback must use only completed,
paid and revealed exploration results, including explicitly acquired monitoring
pairs. Unexplored true labels, outcomes and costs must never enter feedback.
GT is optional offline evaluation, not a requirement of real acquisition.
For replay without GT use `evaluate_gt = false` and bind the target-space hash to
the reference prior-structure table; no GT table is staged or required. Keep any
GT evaluation outputs out of acquisition. Monitoring labels remain held out of training until the final
pool update. Record the monitoring draw, all attempted monitor costs, failures,
and final release. The original fixed GT space evaluates accuracy on that space;
do not describe it as unseen-substrate generalization or convert it to feedback.

Validate fixed cardinality (including search timeout and the final remainder),
selection, low/negative gain continuation, full-pool coverage, leakage
boundaries, idempotent accounting, packaging and model-update recovery before
submission. Assess common-cost MAE, common-interval curve area and cost to target.
Match batch size when comparing acquisition ordering, and report monitoring and
model-update overhead separately. Never combine prior dynamic-batch observations
with the new fixed-batch trajectory as one experiment.
