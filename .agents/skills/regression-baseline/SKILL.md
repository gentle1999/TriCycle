---
name: regression-baseline
description: Prepare BEE/RBMAL, XGBoost/continuous-BALD, RF/grouped-KB, or Chemprop CGR with continuous BALD or grouped KB through the shared SAR/Bohr lifecycle.
---

# Literature Regression Baseline Rounds

Use the [combination guide](../../../docs/regression-baseline-combinations.md)
and [request examples](../../../configs/sampling-baselines). These are independent
model/acquisition combinations, not replacements for a frozen RxnResid replay.

1. Select an explicit canonical strategy and configuration. Read source bindings
   from the SAR asset manifest; do not duplicate commits or weight hashes here.
2. Require separate revealed and unlabeled pool CSVs, complete native path
   identities, and an explicit ene/diene substrate map. Retain all valid path
   labels without target averaging or minimization.
3. Check BEE's local assets and hashes or Souza's independently available
   descriptors and documented feature protocol. Missing assets or descriptors
   are errors, not permission to change the model or silently omit features.
   Chemprop CGR combinations require atom-mapped, atom-conserving native reaction
   SMILES and the existing Chemprop GPU environment. Keep their ensemble/training
   settings explicit. They are additional engineering combinations, not paper
   reproductions. Do not infer missing production atom maps.
   For Minot, set `model.member_workers` and per-member `model.n_jobs` explicitly
   to fit the allocated CPU cores. `n_jobs=-1` enables native all-core XGBoost
   fitting; pair it with one member worker to avoid nested all-core contention.
   Set prepare's `--cpu-threads` / `cpu_threads` to the allocated core budget
   for this policy. The shared worker otherwise retains an OpenMP ceiling of
   one, which also constrains XGBoost. Verify the recorded native OpenMP pools.
   Compare early and late cumulative data when selecting the execution policy.
   Member fits may run concurrently, while TPE
   trials, folds and prediction reduction retain their ordered protocol. A
   concurrency change requires a real serial/parallel equivalence smoke before
   replacing established experiment jobs.
   For Chemprop, `model.member_workers` selects isolated training processes on
   the assigned GPU, with serial fitting as the omitted-field default. Keep
   model seeds, ordered reductions, loader settings and KB update dependencies.
   Require real serial/concurrent prediction, residual and selection equivalence
   plus measured speedup; the KB smoke must exercise a temporary-label refit.
   Preserve old jobs until both combinations pass the requested acceptance gate.
4. Use `tricycle-agent regression-baseline plan --request <TOML>`. Planning is
   local and does not fit, install dependencies or access services.
5. Prepare with `tricycle-agent regression-baseline prepare`, an explicit
   `--group-config`, and a new task-owned `--out-dir`. This reuses SAR's catalog,
   environment initialization, worker, compact outputs and immutable inputs.
   One experiment/suite uses one persistent Bohr job group across all
   combinations, seeds and rounds. Create the group at most once, persist its
   public ID at the suite root, and reuse it in every later group configuration.
   Do not pass a new `--job-group-name` for each trajectory or round. Concurrent
   launchers must share a locked group-creation receipt. Inspect the actual
   submission group IDs, not just equal group names. Changing a local group
   field does not move previously submitted jobs.
   Pass `bohr-round.toml` through the existing Bohr batch prepare/submit/status/
   download skills under the user's authorization. All training, including
   Souza's temporary KB refits, executes in that worker.
   If package downloads fail, preserve the failure and optionally prepare a new
   run with `--wheelhouse` containing verified, compatible wheels satisfying the
   same dependency requirements. This selects offline package transport through
   the shared initializer; it does not authorize dependency or model changes.
6. Inspect model predictions, selected pairs and expanded path IDs. Continuous
   BALD residual width uses revealed-only grouped OOF residuals. All KB temporary
   labels must never enter the permanent revealed dataset.
   Successful downloads default to `results/{predictions.csv,selection.json,
   status.csv,run.json}` and one `worker.log`. Selected paths live only in
   `selection.json`; the manifest hashes only published files. Use prepare's
   `--retain-checkpoint` or `--retain-diagnostics` only when those outputs are
   needed. Failures retain diagnostics automatically. Validate collection in a
   new destination; never rewrite historical downloads to compact them.
7. Obtain real labels through the caller's established oracle workflow, then
   create the next partition and round request. Preparation submits nothing and
   does not resume the existing RxnResid replay controller.

Require real Bohr smoke training/inference and validated downloaded outputs
before accepting a new backend. Local `regression_round run` is only a worker/
developer diagnostic, not this acceptance test. Preserve failures, use the
configured device/dependencies, and do not alter scientific settings to pass.

Document the regression adaptations and any unused whole-block budget. Do not
describe these combinations as exact original-paper reproductions. Minot's
geometric GNN is downstream and excluded from this active-learning baseline.

## Closed-pool trajectory smoke

Use `tricycle-agent regression-trajectory plan|prepare` with the documented
trajectory request when the user requests multiple matched-model sampling rounds.
Supply a complete oracle, a separate fixed full-space evaluation table, unique
pair costs and explicit cost provenance. Reuse the selected round's model,
initialization, seed and dependency protocol. State any reduced smoke training
settings; never present synthetic labels, descriptors or costs as real evidence.

Set `--training-timeout-seconds` (or the Python `training_timeout_seconds`
keyword) for the entire trajectory, not a single fit. The platform
`--max-run-time` is in minutes and independently includes initialization; it
does not override SAR's default two-hour CPU training-stage limit. Preserve
scientific settings when adjusting these scheduling limits.

Submit the prepared request through the same authorized Bohr batch lifecycle.
Each checkpoint trains on cumulative true labels and evaluates before acquisition;
the final checkpoint acquires nothing. Missing cost coverage, label leakage or
whole-block no-progress is a failure, not permission to alter the strategy.
Inspect downloaded `results/{records.sqlite,checkpoints.csv,status.csv,run.json}`
and run `python -m tricycle_sampling.regression_trajectory verify --out-dir
<results>`. This recomputes metrics and costs from exact per-round ledger inputs.
Keep failure snapshots; a partial trajectory has no automatic fit-resume path.
Use offline analysis for curves and identify full-space training overlap.

## Established historical calculation spaces

Use `replay_mode = "historical-label-replay"` with the documented complete
`candidates_csv` and attempted `initial_pairs_csv` when the established space
includes calculation failures or independent GT path identities. Preserve its
prior structural enumeration, every successful native oracle path, and all
attempted pairs. Failed attempts incur cost without entering training.
Use `sampling_seed` for the initial draw and keep the round's model `seed`
independent. Reuse frozen initial batches and the established cost accounting;
never restrict the space to successful calculations just to fit the smoke
contract. Planning, Bohr submission, compact collection and independent
verification use the same trajectory entry points.

## Portable configuration and result export

For a requested independent figure/results delivery, use the mixed-SAR export
workflow in [reproducible results](../../../docs/reproducible-results.md#mixed-sar-regression-baseline-figure-packages).
Supply the original hash-bound substrate table alongside baseline and sampling
reports. The runtime publisher owns metric/cost verification; analysis owns figure
assembly. Keep shared data, source/asset bindings, actual per-round fit settings,
seeds, incremental selections and lossless GT predictions; exclude model weights,
installed environments and raw logs. Verify and redraw from an extracted package
outside the checkout. Do not call figure reproduction a full training rerun.
