# Intelligent sampling v3

V3 is the adopted default for new intelligent sampling tasks. Use the maintained
v3 request for standalone campaigns; the matched suite also defaults to v3.
V1 and v2 records retain their original protocol identities and are comparison
evidence, not defaults for new tasks. An explicit request is required to select
an alternative protocol.

Select `decision_protocol.name = "autonomous-core-hours-mae-v3"` through the
existing `tricycle_sampling.replay.campaign` or `replay.suite` entry point.
The [v3 request](../configs/intelligent-sampling-v3.toml) runs the intelligent
strategy. V3 preserves v1's main-model training, full-pool acquisition, coverage
and cost guidance, one batch review, cost accounting, and isolated GT evaluation.
It removes the auxiliary model and the fixed initial validation panel. This is
a scientific protocol change; existing v1 results keep their original identity.

## Round sequence

1. Train the main model from scratch on all valid initial labels. Do not split
   off validation pairs. Initial error feedback is explicitly unavailable.
2. Predict every unselected candidate with the current main model. Aggregate
   route predictions and uncertainty, compute structural novelty and coverage,
   and estimate core-hours using only revealed costs and structural workload.
3. Let the configured decision agent retain, adjust, or replace its safe numeric
   acquisition formula using available evidence. Apply the formula to the whole
   remaining pool, then allow the existing single batch review. The v1 coverage
   and cost reference remains advisory. Batch size and budget rules are unchanged.
4. Reveal the selected batch's proxy labels and costs. Before training on those
   labels, predict them with the previous main checkpoint and record residuals.
   Group these residuals using the previous batch's structural features and
   retain support counts and the fraction producing valid labels.
5. Update only the main model using all cumulative valid labels and its own
   previous checkpoint. If the batch has no valid labels, reuse the checkpoint
   under the existing rule and mark error feedback unavailable. Failed selected
   calculations remain charged under the frozen cost ledger.
6. Evaluate the main model against frozen GT separately. GT outcomes never enter
   acquisition, formula review, stopping, or model selection.

Pre-update errors measure difficulty on selected new samples, not population
MAE or causal sampling gains. Different batches cannot be treated as a fixed
validation trend. Missing feedback is not zero error. Main-model training errors
do not substitute for pre-update feedback. Regional residuals are supplied as
batch evidence; unsupported candidate regions receive no fabricated error.

## Contracts and ownership

`tricycle-sampling/replay` owns the protocol, worker sequence, evidence compiler,
decision validation, and audit. SAR owns the unchanged training and inference
interfaces. Bohr owns submission, recovery, and transfer. There is no separate
v3 worker implementation or duplicated model backend.

V3 requests reject `validation_panels` and worker `validation_pair_ids`.
Workers produce `pre-update-metrics.json` and, when labels and a previous model
exist, `pre-update-predictions.csv`. The shared `model-metrics.json` evidence slot
has role `selected-batch-pre-update`, feedback policy `main-model-pre-update`,
and explicit availability status. It contains no auxiliary validation metrics.
The initial round and batches without valid new labels omit MAE/RMSE rather
than filling zeros. The evidence checkpoint is the previous main model, while
candidate predictions are bound to the updated main model.

`feedback.json` uses `tricycle.mae-feedback/v3`. The numeric decision context
contains `observed_pair_count` and available `pre_update_mae`/`pre_update_rmse`.
Decision briefs omit validation panels, validation trends, hardest holdout pairs,
and `validation_region_*` candidate features. Safe-DSL response schema v2 remains
unchanged; its schema version is independent of the scientific v3 protocol.

Independent audit recomputes pre-update metrics, checks new-label identity and
previous-checkpoint binding, and rejects auxiliary outputs. The dedicated v1
auxiliary-panel monitor is not applicable to v3. Use campaign status/collect,
acquisition reports, and lifecycle/decision audits instead.

## Execution and comparison

Prepare a new run; do not refresh bindings or resume an existing v1 trajectory
as v3. Preserve the selected reference's complete training recipe, initial sets,
data and model bindings, evaluation, decision agent, budget milestones, and Bohr
resources. Record their equality and the explicit feedback change before live
submission. Use the existing campaign `watch --live --allow-submit` lifecycle
within the user's execution authorization. An explicit local `--run-dir` is
supported when the default run mount is unavailable.

Compare v3 against v1 at matched seeds and core-hour budgets using the latest
affordable checkpoint. Distinguish any unmatched data/model settings in other
baselines. Removing auxiliary training reduces that overhead but does not prove
unchanged predictive performance or improved acquisition efficiency.
