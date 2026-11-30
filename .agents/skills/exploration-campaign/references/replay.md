# Sampling Replay Supervision

## Matched sampling experiments

For a new matched comparison use `python -m tricycle_sampling.replay.suite prepare --config configs/dpa-unified-sampling-suite.toml`. Preparation is local and reads no credentials or network. Check suite/preflight bindings for shared data, initial sets, auxiliary panels, training, and evaluation. After experiment execution is authorized, advance with `watch --run-dir <suite> --live --allow-submit`. `service-file --run-dir <suite> --allow-submit` generates an independent launchd file without installing it.

Read comparison methods from `sampling_strategies`. Baselines use the shared numerical adapter; intelligent strategies follow their selected protocol. Check `suite.json`, `preflight.json`, and each `experiment.json` for initial sets, seed/round counts, batch sizes, epochs, evaluation, and concurrency limits. Supported preparation shapes constrain this suite, not every campaign's budget.

Bind the additional all-input-pair CPU ledger for realized experiment cost:
`requested-pair-costs.csv`, column `requested_total_core_hours`, unit `core_hours`.
Record its project, path, SHA-256, missing counts and file-attribution evidence.
Charge every selected pair once, including initial selections and attempts with
no valid label. Failed optimizations and retries remain in the file-level sum.
Do not replace this ledger with the native reaction-space pair summary or add
both totals. Strict preparation rejects incomplete CPU evidence; preserve known
lower bounds and unassigned files, and never weaken that gate implicitly.
Actual future costs remain private to replay until the pair is selected.

`autonomous-core-hours-mae-v1` compares GT MAE at fixed cumulative proxy core-hour budgets using only the latest completed checkpoint within each budget. Do not extrapolate or stop/switch based on GT performance. Estimate costs from revealed history only, without unknown actual costs in acquisition. Evaluation nodes are not hard spending guarantees. Fixed proxy-panel feedback differs from main-model full-pool GT error. Read seed launch gates from `rollout.pilot_evaluations`; do not eliminate strategies by evaluation error.

All jobs share a persistent Bohr group. Isolate failures per seed and preserve inflight state, accepted decisions, and receipts. Never resubmit blindly. Source/config/data/worker hash mismatches reject continuation by default; do not refresh historical hashes to migrate experiments.

For replay supervision, maintain state once per seed trajectory: resume from
`seed-XX/state.json` and inspect `seed-XX/state-events.json` for compact operational
transitions. Do not copy controller state or its journal into individual round
submissions. Ordinary polls update only current state; old `history/*.json`
snapshots remain historical evidence. A journal event ahead of the current state
revision may be an interrupted write, not a committed transition. Keep per-round
submission receipts, decision evidence, and sampling history unchanged.

For user-authorized blocked-trajectory email, follow the
[alert guide](../../../../docs/trajectory-alerts.md). Configure SMTP host, port, TLS,
credentials, sender, and recipients through environment variables, and explicitly
enable `TRICYCLE_TRAJECTORY_ALERTS_ENABLED`. The reporting subagent works in English
but authors equivalent English and Chinese email fields as the requested exception.
It must not send mail, choose recipients, change scientific work, or infer a proven
root cause from an error alone. The controller validates its response and delegates
delivery to the shared SMTP service. Keep outbox evidence/drafts/receipts under
`.tricycle/alerts`, not in every round. Inspect exhausted deliveries and use an
explicit `alerts scan --live --retry-failed` after repair; do not delete deduplication
receipts or resume scientific work merely to resend an alert. An independent alert
observer can monitor existing blocked states without changing frozen controller
bindings. Dry-run inspection never calls the agent or sends email.

If the user explicitly authorizes continuation after storage adaptation, first compare source assets matching original hashes and verify byte-equivalent inputs, then create a separate audit receipt under the package README's `storage-compatibility.json` contract. Only reviewed storage-compatible changes are allowed; retain original configuration/hashes and scientific protocol/budgets.

Optional intelligent variants come from `replay.suite.AGENT_VARIANTS`; current configuration determines comparisons. Job counts, audits, and figure layout must match it. Seed-watch supervises the selected strategy; formula recovery follows each tool's protocol scope. Intelligent DSL audits support intelligent references/expressions and do not replace complete numerical acceptance of deterministic baselines. Also check platform audit pagination limits. See the [experiment/recovery guide](../../../../docs/mae-intelligent-sampling.md), [methods](../../../../docs/sampling-baselines.md), and [package interfaces](../../../../packages/tricycle-sampling/README.md).

## Historical-label replay

For v1 round campaigns or suites without GT, set `evaluate_gt = false` in the
new request. Readiness then needs no `evaluation` table; GT is neither staged
nor inferred. Use `round-summary.json` for completed-round evidence, pilot gates,
recovery and lifecycle auditing. Collection produces `sampling-rounds.json`;
reports must not fabricate GT metrics. Feedback still uses only revealed
labels, including the auxiliary panel drawn from the initial acquired set.
Omitting the option preserves evaluated replay and strict GT output checks.
Keep historical frozen requests unchanged; see the [entry-point guide](../../../../docs/intelligent-replay.md).

When explicitly selected, new replay experiments use `python -m tricycle_sampling.replay.suite prepare` and `configs/dpa-unified-sampling-suite.toml`. Existing single experiments recover through `python -m tricycle_sampling.replay.campaign` using their run-local configuration. See [intelligent replay](../../../../docs/intelligent-replay.md). Historical experiment operation records are local research archives, not defaults for new campaigns. Replay does not enter the QM preparing stage above.

Create new trajectories from validated baseline initial sets and **retrain from those sets**, without baseline checkpoints or later baseline selections. Main/independent validation models use requested epochs. Reveal historical labels only for selected pairs round by round; latest GT is exclusively final evaluation. After SAR download/RDKit analysis, the agent writes a formula; `tricycle_sampling.replay.selection.select_round` selects deterministically and records audit evidence before training the trajectory's next model. Generic QM still uses `exploration.round`; replay does not depend back on exploration/tools.

Dry-run does not connect. Live startup needs `--live --allow-submit` within prepared seed/round budgets. All replay Bohr tasks, including five trajectories and appended rounds, reuse the CLI group ID in root `job-group.json`, created once under a shared file lock before first submission. Never create groups per seed/round. Cancellation/resubmission requires explicit authorization and preserved old receipts; changing a local group field does not migrate submitted jobs.

### Decision failures and bounded correction

Each seed runs an independent decision process without a shared serial model-execution lock. Read model/reasoning from `decision_agent` and timeout from `agent_timeout_seconds`. Format, task-hash, formula, numerical, process, and timeout failures preserve rejected-attempts and feed concrete errors back to the model. `max_decision_attempts` bounds retries; exhaustion blocks only that seed. Accept formulas only after full-pool prevalidation, without changing completed selections. Uncertain submission still requires receipt reconciliation.

For a new replay run that should bill the OpenAI API account rather than the
ChatGPT/Codex plan, set `[decision_agent] auth_mode = "api_key"` and provide
`TRICYCLE_DECISION_AGENT_API_KEY` to the live supervisor. The controller passes
it as `CODEX_API_KEY` only to decision/review children; no key is written to
run records or configuration. An unset key stops the call without falling back
to ChatGPT authentication. The omitted/default `inherit` mode retains existing
CLI authentication. Preserve frozen run configurations and prepare a new run
when changing this binding.

Replay Bohr `max_reschedule_times` defaults to 2 and accepts nonnegative integers in `[bohr]`. The adapter passes CLI `--max_reschedule_times`, and each `job-spec.json` records it. Node reclamation/physical-host failures may trigger up to two whole-round platform reruns; this does not imply mid-round checkpoint resume. Submission API retries remain disabled (`submit_retry_mode = none`), and existing jobs are unchanged. Adapter defaults are authoritative; configuration affects future submissions only.

Validation failures enter automatic agent repair with the exact error, last accepted round formula, and separately labeled rejected proposal. The agent makes the minimal necessary correction; the controller revalidates and continues automatically. `retain` refers only to the accepted previous round, never a failed proposal. After exhaustion, user-authorized repairs use the package README's `decision-controller-amendment.json` and task-bound `recovery-authorization.json` contracts. Preserve original hashes and rejection counters, allow only the explicitly bounded additional attempts, and disclose the intervention in comparisons. Do not use the storage-compatibility receipt for decision-protocol changes.

### Decision delivery and recovery

Controllers generate `decision-brief.json` and `response-schema.json`; agents review supplied evidence and return formulas/analysis. See [replay decision materials and response](../../agent-authored-acquisition/SKILL.md#replay-decision-materials-and-response) for fields, task bindings, and invocation boundaries. Supervisors check complete raw evidence, response bindings, and full-pool validation before advancing, preserving accepted decisions/selections. Unknown `decision_protocol` fields or contradictory objectives are rejected; recovery must not silently disable feedback/review.

Report model 401/invalid API key/expired token failures as authentication issues, not formula-correction retries. For inherited authentication, compare failed-call startup with local login refresh time; for API-key mode, verify the configured key's availability and validity. Preserve failures and resume only unfinished selection decisions; do not retrain completed rounds or resubmit existing jobs.

Independent `tools.balance_alert` provides balance warnings without consuming model quota or changing experiment budgets. Enable only after configuring a real balance adapter, threshold, and SMTP recipients; see [balance alerts](../../../../docs/balance-alert.md). Authentication failure and exhausted balance are distinct; 401 alone does not prove low balance.

### Single-space comparison suites

`python -m tricycle_sampling.replay.suite prepare --config configs/dpa-unified-sampling-suite.toml` prepares five literature baselines and intelligent sampling locally. `suite.json` records root/config hash/initial sets; `preflight.json` records all first-round input preparation and initial-set consistency. The old hardcoded one-off DPA preparation script is removed. After startup authorization, use suite `watch --live --allow-submit` or `service-file`.

Deterministic `sampling_strategy` choices come from `replay.baselines.STRATEGIES`, containing current literature baselines only. New preparations record current `sampling_experiment` schema; missing/unsupported old schemas do not trigger fallback algorithms. Preserve old records and prepare new runs for recomputation. Other generic `candidate.select` strategies are unaffected. Baselines run numerically without model calls and are not labeled agent-authored. Preserve full `baseline-ranking.json`, `baseline-selection-request.json`, and preparation-frozen implementation hash.

With `bohr.shared_group_dir`, all experiments create/reuse one group under shared lock with durable receipt. `rollout.pilot_evaluations=3` holds seed01–04 until that strategy's seed00 third evaluation, then advances automatically. Do not skip remaining seeds because error is high or clear uncertain-submission markers to resubmit.

When the user explicitly requests maximal seed parallelism, `rollout.pilot_evaluations = 0` lets all five trajectories advance independently. Before changing active scheduling, pause local supervision, await released seed-operation locks, archive original config/hash, record authorization, and update config hash while preserving receipts/state. This changes launch order only, not seed/round/sample budgets; rounds within a trajectory remain sequential.

For authorized additional static strategies, create separate trajectories per space/strategy without editing active frozen configurations. `rits-zero-shot-da` and `autode` aleatoric-uncertainty/predictive-uncertainty reuse DPA's deterministic implementation: sum uncertainties across unlabeled prior product routes, rank descending, break ties by pair ID. Per seed, match first-round inputs, initial pairs, fixed validation panel, data/hashes, version, epochs, and core-hour nodes to existing same-space controls. Never reuse another strategy's checkpoint or GT ranking. Update sampling plans, supervisor lists, experiment/trajectory/job totals, and status reports together.

### Validation MAE monitoring

`python -m tricycle_sampling.replay.validation_monitor --run-dir <root-containing-sampling-plan.json>` reads only completed rounds validated for worker-output hashes, source version, fixed panel, and no training leakage. It produces `VALIDATION_MAE_REPORT.md`, latest/history CSV, and source-hashed JSON. Supervisors may call `update(root)` and include the report in their overview without changing training/decisions or preserving historical controller source.

Distinguish auxiliary holdout MAE on the fixed initial panel from main-model full-GT MAE. The latter is read-only evaluation, excluded from acquisition. Show per-seed last completed round, stage, MAE, change from prior completed round, sample count, and cumulative core-hours. Missing results remain missing, not zero. Strategy means of each seed's latest values are monitoring summaries, not fair rankings across different rounds/costs.

For requested cost/GT-error figures use `analysis.sampling.replay_sampling_panels`. Freeze completed checkpoints from a root with sampling-plan.json or suite.json, then render in the report environment. Layout actual spaces; upper panels show GT MAE and lower panels paired same-seed/same-cost method-minus-reference differences. New comparisons use predictive uncertainty as reference; historical snapshots retain random when present.

Static lines are dashed, intelligent solid; bands show sample SD. Record available seed count at every incomplete-trajectory point and mark incomplete coverage under the plotting interface; no band for n=1. Use latest completed budget-eligible checkpoints within observed cost coverage, without extrapolation. Lower panels aggregate paired-seed differences only. Report fixed auxiliary-panel MAE separately from full-pool GT MAE.

For an authorized English-versus-Chinese policy comparison, use the offline `analysis.sampling.language_comparison` observer with a hash-bound comparison plan; see the [analysis interface](../../../../analysis/README.md). Preserve historical records and freeze reference evidence before waiting. Compare paired seeds at the original budgets only after English trajectories complete or block, report partial coverage, and disclose other policy/infrastructure differences. Keep these GT comparisons outside acquisition evidence. The observer never submits or retries experimental work.

Apply [run record scope](../../../../docs/run-records.md): new comparison plans, snapshots, figures, and reports belong under `reports/`. Keep execution decisions, rejected attempts, receipts, and necessary recovery state in the owning run. Independent source backups, code diffs, and repository-wide repair audits belong under `artifacts/audits/`; a run stores only the intervention receipt and evidence path/hash. Preserve already-bound historical evidence paths.

### Shared assets and compact inputs

New replay `asset_store` points at project-level storage, defaulting to `artifacts/task-assets` under the working directory. Validate `asset-references.json`, per-round `input-assets.json`, and bindings; submit through current controllers/adapters. New runs retain no `assets/`, `private/`, per-round `input/`, or corresponding symlinks.

`input-assets.json` binds complete round delivery. Local reads use `input_file`; adapters materialize complete upload inputs temporarily and clean them automatically. Recovery/audits check shared assets and checkpoint chains. Stop on missing/changed assets instead of changing hashes or borrowing trajectory models. Downloads/results are shared by hash; moving/archiving runs must preserve referenced stores. Do not refresh historical bindings; after structural changes prepare new runs under the same scientific protocol.

Sampling downloads select only worker `outputs/round/`. Training staging/upload assets are not results. Workers publish new weights, predictions, metrics, and logs under the result manifest. Reused previous weights return only hash-bound `output_references`; the controller restores local references from that trajectory's inputs without downloading the model again. Do not widen backward_files to the entire workspace or add refit input weights/preprocessed data to results.
