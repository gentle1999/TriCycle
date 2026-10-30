# QM Evidence Preparation and Execution

## Prepare model evidence

Prepare `tricycle_sampling.acquisition_worker` for the complete remaining pool, first staging the validated SAR environment/package locally:

```bash
uv run --package tricycle-sampling --extra replay python -m tricycle_sampling.acquisition_worker \
  --prepare-bundle /absolute/worker-input
```

This generates `run.sh` and reuses `tricycle_sar.sampling_runtime`. Supply the current checkpoint, remaining-candidate CSV, labeled holdout/cross-validation CSV, and the request from `configs/example-agent-acquisition-worker.toml`. Adjust ID/target columns, units, paths, and `model_snapshot_id` to actual inputs. Candidate rows exclude the current selected batch. Reuse `tricycle_sar.get_backend("rxnresid").inference_command`, without another installer or copied tools scripts.

Bohr runs `bash run.sh agent-acquisition-worker.toml`; shared startup initializes the environment and runs the package with its Python after verifying source/backend bindings. This task infers both candidate and validation tables through `bohr.compute.plan/submit`; single native inference uses `sar.infer`. See [example-agent-acquisition-bohr-request.toml](../../../../configs/example-agent-acquisition-bohr-request.toml).

Use the same checkpoint for remaining candidates and validation. Predictions must match input IDs one-to-one and include at least `prediction`, `epistemic_variance`, `aleatoric_variance`, and `predictive_variance`. Compute unit-bearing MAE/RMSE from labeled data explicitly marked held-out or cross-validation. The worker only infers/writes outputs: no selection, submission, or checkpoint update. To reflect new labels, finish training/fine-tuning first and supply the actual resulting checkpoint.

Include `outputs/agent-acquisition/` in returned SAR files:

- `candidate-model-signals.csv`: complete remaining rows, predictions, uncertainty, `model_snapshot_id`.
- `validation-predictions.csv` / `model-metrics.json`: predictions, targets, validation role, metrics.
- `worker-report.json`: checkpoint, candidate-space, RxnResid source-tree/output hashes, and candidate-ID coverage.

After downloading/checking both SAR and current calculation workers, merge signals into payload by `candidate_id`. Put model-metrics values in both `observed_metrics` and `context.model_metrics`; record its SHA-256 in `evidence.model_evaluation`. Retain signals/report hashes in candidate-space evidence or `author_notes`.

Require successful SAR worker execution and matching candidate count, ID hash, and output hashes. Missing rows, failed workers, or incomplete reports preclude using partial predictions. Predictions bind the requested checkpoint; if inference ran alongside new-label calculations, it does not include those labels' training effect and cannot be called an updated model snapshot.

## RDKit structural analysis for each round

Do not infer novelty, density, functional-group counts, or reaction edits from a language model's impression of SMILES/images/chemical intuition. After all downloads validate, run repository RDKit analysis on the full unsampled pool and labeled structures. Repair parse failures or incomplete IDs before proceeding; partial features are insufficient.

```bash
uv run --package tricycle-sampling --extra replay python -m tricycle_sampling.structure_analysis \
  --candidates /absolute/path/to/remaining-candidates.csv \
  --labeled /absolute/path/to/all-previously-labeled-reactions.csv \
  --candidate-id-column candidate_id \
  --reaction-smiles-column mapped_reaction_smiles \
  --labeled-id-column candidate_id \
  --labeled-reaction-smiles-column mapped_reaction_smiles \
  --output-dir /absolute/path/to/persistent-round-analysis/structure-analysis
```

Use actual column names. Omit `--labeled` only for a genuinely empty initial history and record that fact. Then `sampled_novelty` is 1.0 for every candidate and does not discriminate ranking or demonstrate an observed coverage gap. Use a new persistent output directory each round, never temporary evidence.

Outputs:

- `structure-features.csv`: original fields plus normalized reaction SMILES; reactant/product atom and complexity descriptors; product stereocenters; mapped bond formation/breaking/order edits where available; nearest-labeled similarity; `sampled_novelty`; unsampled local density.
- `structure-analysis.json`: input/tool hashes, RDKit version, Morgan settings, feature definitions, ID coverage, distributions, and output hashes.

Reaction similarity is the mean of reactant- and product-side Morgan Tanimoto similarities, default radius=2, 2048 bits, chirality enabled. `sampled_novelty = 1 -` maximum similarity to labeled candidates. `pool_local_density` is mean similarity to up to 10 nearest other unsampled candidates. Remove atom maps from canonical SMILES/fingerprints; use complete mappings separately for bond-edit counts. The tool neither normalizes tautomers/charges nor predicts 3D conformations/barriers. Do not overinterpret descriptors as actual reactivity.

Merge features, `candidate-model-signals.csv`, and complete remaining pool one-to-one by `candidate_id`, checking duplicate/missing/extra IDs. Store required features as numeric payload values; never align by row position. V1 must reference tool-generated `sampled_novelty` and, when structural variation exists and matters to the objective, at least one additional discriminating feature such as density, product ring count, or bond edits. Document constant/unmapped/unavailable features and skip them instead of inventing values.

Actually inspect report summaries/features and representative IDs/normalized SMILES in high/low novelty/density regions. Group validation predictions by alignable descriptors, structure clusters, or predefined substructures; inspect group MAE/RMSE, residual bias, and support. Use training/selection-validation only, never final test data to tune acquisition. Where structures/IDs align, compare error hotspots with coverage gaps/distribution shifts. State insufficient sample support instead of making strong regional claims.

If needed signals are absent, first generate candidate features using RDKit substructure matching or another deterministic chemical analysis. Record complete SMARTS/definitions, tool/version, input/output hashes, and checked candidate/structure examples before adding numeric fields. Unencoded subjective claims such as “more reactive” or “more crowded” cannot become scores.

`metadata.agent_acquisition.author_notes` records tool/version/hash, structure/model evidence hashes, major distributions/gaps, grouped errors/support, supporting IDs/structures, chosen/discarded signals, term rationale, cost limitations, and uncertainty. Store absolute feature/report paths and SHA-256 under `evidence.structure_analysis`. `exploration.round` writes formula/context/evidence/notes into hashed `acquisition-function.toml` and trace; preserve referenced raw files for review.

## Pre-decision checks and cost definition

Before `exploration.round`, verify:

- Previous calculations ended. `bohr-batch-status` must show every worker in `status.tsv` as `SUCCEEDED` or `FAILED`, with no RUNNING/PENDING/QUERY_FAILED. Then use `bohr-batch-download` for every worker. Every local `download-results.tsv` entry must be `DOWNLOADED`, with all files listed by corresponding `download-manifest.txt` present. Put report absolute path/SHA-256 in `metadata.agent_acquisition.evidence.downloaded_results`, and status path/SHA-256 in `evidence.calculation_status`. Local validation rejects missing reports, hash mismatch, running/undownloaded workers, or missing files.
- Complete unsampled pool, previous `candidate-pool.tsv`, `selected-candidates.tsv`, and available labels, with SHA-256 records.
- Every payload has `product_count` (prior possible products for the substrate pair) and `mean_product_atom_count` (their mean atom count). Compute missing values from enumeration outputs; do not silently substitute substrate atom count.
- `sampled_novelty`, `pool_local_density`, and mapped edits come from RDKit artifacts joined by ID. Record Morgan/novelty definitions in `context.sampled_distribution.novelty_definition` and table/report hashes in `evidence.structure_analysis`.
- Current `model_snapshot`, checkpoint hash, validation quality, and evaluation artifact. Prefer snapshot-bound holdout/cross-validation metrics over training error as generalization evidence.
- At least one identical metric appears in top-level `observed_metrics` and `metadata.agent_acquisition.context.model_metrics`; runtime validates agreement.
- `context.sampled_distribution` records sampled count, key descriptor distributions, gaps/sparse regions. Explicitly record empty history; no history does not mean covered space. Even an empty history requires local completed-calculation/status/download evidence.
- `context.model_metrics` records actual values, directions, and units. Explain any metric used by the expression in rationale.

For fitted cost relationships, retain training-data artifact hashes and model form. Without calibration, use a transparent proxy and state that it is neither actual Bohr charges nor runtime. V1 requires `cost_expression` using both `product_count` and `mean_product_atom_count`; their product is a linear workload proxy. Other explicit relationships require model/history support and explanation.

## Author and execute

1. Complete prior status/download checks. If workers run or results are missing, pause this decision and finish the Bohr lifecycle first.
2. Update labels/history/model evaluation from downloads. Run/review RDKit outputs for sampled/unsampled distributions and grouped validation residuals, using support counts to identify defensible hotspots/gaps.
3. Evaluate cost for all remaining candidates and inspect total, median, 90th percentile, and maximum; sampling recomputes/persists these statistics.
4. Author `expression` from validation/support, prediction/uncertainty, structure/coverage, and cost evidence. V1 must use candidate `sampled_novelty`, `context.sampled_distribution`, `context.model_metrics`, and `estimated_cost`, plus additional relevant discriminating structure where available. Explain relative-ranking effects rather than only multiplying by a global constant. Adapt to observed evidence/benefit; autonomous MAE permits justified retain without forced formula changes or v1 feature constraints.
5. Put formula, concise rationale, analysis summary, context, and evidence hashes in `metadata.agent_acquisition`, then run:

```bash
uv run --package tricycle-agent tricycle-agent run \
  exploration.round configs/example-agent-authored-exploration-round-request.toml \
  --run-id adaptive-round-001
```

This only selects/records locally. Execute selections through a separate Bohr compute/batch-submit request; wait for completion/download before the next agent decision.

## Historical replay worker

Replay trajectories use `packages/tricycle-sampling/src/tricycle_sampling/replay/worker.py`. Main training uses all revealed labels. V3 removes auxiliary training and fixed panels entirely; use main-model pre-update residuals and the [v3 guide](../../../../docs/intelligent-sampling-v3.md). The auxiliary-model instructions in this paragraph apply to v1. The independent auxiliary model trains from scratch while excluding fixed `validation_pair_ids`; only absent explicit panels use the worker's deterministic one-fifth holdout. `model-metrics.json` identifies auxiliary checkpoint hash, training/validation pair lists, and metric ownership. Do not call these main-model holdout errors.

Remaining-candidate signals come from the main model, summing uncertainty over all prior enumerated products per substrate pair. Local `packages/tricycle-sampling/src/tricycle_sampling/replay/campaign.py` validates complete coverage, executes RDKit, generates grouped validation errors/history, and produces a decision directory containing only sampling evidence. The agent returns formulas/analysis without accessing GT evaluation files or submitting Bohr. See [intelligent replay](../../../../docs/intelligent-replay.md).
