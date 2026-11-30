# Offline analysis and plotting

`analysis/` contains offline result analysis and scientific plotting, sharing this directory's `pyproject.toml` and `uv.lock`. Model tasks, sampling decisions, environment setup, and scientific result validation belong to `packages/`. Analysis consumes those interfaces and experiment artifacts; packages must not depend on `analysis`.

New analysis outputs belong in `reports/<topic>/<report-id>/`, outside source runs; see [run record scope](../docs/run-records.md). This includes frozen comparison snapshots, tables, figures, and comparison-observer status/logs. Read original run evidence in place and reference its paths/hashes instead of copying entire runs. Reaction-collection distribution defaults to `reports/<date>/<timestamp>/reaction-collection-distribution/`; explicit output directories remain supported.

| Location | Contents |
| --- | --- |
| `report_figures.py` | Consistent academic layouts for published five-fold, sampling, and language-policy report figures |
| `rits_geometry_comparison.py` | Matched checkpoint geometry diagnostics using an explicit native RitS source/runtime; never changes acceptance policy |
| `rits_representative_structures.py` | Deterministically select and render raw RitS 3D examples and corresponding 2D substrates from an existing sample-level comparison |
| `product_backward_failure_audit.py` | Frozen result snapshots, substrate descriptors, matched-pair outcomes and molecular structure galleries; exploratory only, without changing screening or execution |
| `substrate_gaussian_cost_scaling.py` | Read-only Gaussian log timing collection and four offline atom-count cost scaling figures |
| `substrate_orca_cost_scaling.py` | Completed Bohr ORCA single-point timing fit and HPC-transfer comparison figure |
| `substrate_space_size_distributions.py` | Complete screened-stock ene/diene atom-count histograms and heavy-atom cutoff distributions |
| `selected_substrate_distributions.py` | Source-bound selected-cohort figures and a single Markdown report with all 2,000 molecular drawings |
| `substrate_hpc_capacity_curve.py` | Offline 90-day concurrent-core curve against an HPC weekly core-hour quota |
| `campaign_scope_p95_cost_revision.py` | Reweight frozen asymmetric-P95 substrate picks to 1,000 per role and project TS/product core-hour scenarios |
| `sar/figures.py` | Five-fold MAE, OOF parity, absolute-error CDF, and GT distribution plots |
| `sar/distributions.py` | Descriptive statistics for overall GT, within-group residuals, and group-mean residuals |
| `sar/distribution_figures.py` | Publication layouts, captions, and provenance for GT distributions |
| `sampling/replay_sampling_panels.py` | Frozen snapshots and plots for current literature baselines and intelligent sampling |
| `sampling/profile_comparison.py` | Five-seed comparisons of explicitly supplied historical v1/v2 trajectory profiles |
| `sampling/intelligent_baseline_figure.py` | Matched log/linear views of frozen baseline and intelligent-profile reports |
| `sampling/language_comparison.py` | Completion observer and paired budget comparisons for English and historical Chinese sampling policies |
| `sampling/threshold_cost.py` | Cost to first reach specified GT MAE, paired comparisons, and threshold coverage |
| `sampling/publication_curves.py` | Three-space sampling curves, empirical full-pool error references, and threshold costs from verified snapshots |
| `sampling/route_audit.py` | Checks executed intelligent decisions, replays rankings, and summarizes stage-specific structure, cost, and route changes |
| `sampling/rxnresid_active_learning_analysis.py` | Cost correction, merging, and plotting of downloaded sampling trajectories |
| `sampling/reaction_collection_distribution.py` | Offline distributions of reaction collections, route coverage, and costs |
| `sampling/cost_efficiency_audit.py` | Reconstruct recorded pair costs, stage-wise gains, threshold attainment and matched-budget errors without model execution |
| `sampling/ts_workflow_costs.py` | Attribute recorded AutoDE TS Gaussian costs to complete searches and final exported TS identities |

Use the specific analysis modules below; no `tools/` forwarding entry points are maintained. `tricycle-sampling` owns structural features, validation feedback, cost metrics, and runtime summaries for online exploration. `tricycle-reaction-db` owns database substrate identity adaptation.

## Usage

For the historical profile comparison, supply the verified trajectory JSON with
`v1_deck/<seed>`, `v1_current/<seed>`, and `v2_current/<seed>` entries for seeds
zero through four. The renderer checks the supported complete-pool profile
shape; it does not select a model, rerun inference, or imply that the older model
binding is a controlled ablation. Its endpoint description is computed from the
input curves. The baseline overlay additionally checks evaluation-space identity
and source hashes from its input reports.

```bash
uv run --project analysis --locked python -m analysis.sampling.profile_comparison \
  --input /path/to/verified-trajectories.json --out-dir /path/to/new-profile-figures
uv run --project analysis --locked python -m analysis.sampling.intelligent_baseline_figure \
  --baseline-report /path/to/baseline-report --trajectory-report /path/to/profile-report \
  --intelligent-version v1 --out-dir /path/to/new-comparison-figures
```

Both preserve latest-affordable-checkpoint aggregation and export source-bound
curve data and figures into fresh directories. They are offline historical
renderers; new intelligent exploration uses the separately configured v3 protocol.
For stock-space projections, class atlases, marginal distributions, and workflow
reports, see the [literature analysis guide](literature/README.md). Report text
must derive counts and outcomes from its bound evidence, not earlier run results.

To render a consistent report figure set from a combined published result package:

```bash
uv run --project analysis --locked python -m analysis.report_figures \
  --report-dir /path/to/combined-result-package --out-dir /path/to/empty-figures
```

This presentation-only renderer checks the selected table hashes against the package inventory,
preserves published statistics and coverage, and exports PNG/PDF/SVG with a source/output manifest,
captions, and alt text. Outputs must be outside the publication; nonempty directories are rejected.
Verify the scientific packages with their owning runtime verifiers before rendering.

Run from the repository root. Analysis entry points read local workspace package interfaces directly; the isolated environment contains analysis dependencies only:

```bash
uv run --project analysis --locked python -m analysis.sar render \
  --result-dir /path/to/result-package --out-dir /path/to/empty-figures
uv run --project analysis --locked python -m analysis.sar distributions \
  --result-dir /path/to/result-package --out-dir /path/to/empty-distributions
uv run --project analysis --locked python -m analysis.sar distributions \
  --result-dir /path/to/result-package --out-dir /path/to/empty-publication --style publication
```

SAR analysis first calls `tricycle_sar.results.verify` to validate scientific results. Outputs must be outside the result package; nonempty output directories are rejected. Five-fold figures export PNG/PDF/SVG. Publication distribution figures export SVG/PDF/PNG/TIFF and record hashes of the actual source and dependency lock. Figure values use the same frozen tables and statistical definitions.

For a two-panel distribution figure read directly from a native reaction-collection CSV:

```bash
uv run --project analysis --locked python -m analysis.sar collection-distributions \
  --dataset /path/to/reaction-collection.csv --out-dir /path/to/empty-figures \
  --aspect-ratio 4 --width-inches 8
```

Inputs must include `activation_gibbs_free_energy_kcal_mol`, `ene_id`, and `diene_id`. Panel a shows overall activation free energy; panel b shows each route value minus its `(ene_id, diene_id)` group mean. All CSV rows receive equal route weight. Single-route groups contribute zero residual; no curve excludes them. Aspect ratio describes the entire canvas, without tight cropping. Outputs include SVG/PDF/PNG/TIFF, statistics, captions, and provenance. This entry point validates CSV fields and finite values without requiring a five-fold model result package.

For the current sampling suite, export a snapshot before rendering in the analysis environment:

```bash
uv run --project analysis --locked python -m analysis.sampling.replay_sampling_panels --help
uv run --project analysis --locked python -m analysis.sampling.reaction_collection_distribution --help
uv run --project analysis --locked python -m analysis.sampling.threshold_cost \
  --run-dir /path/to/sampling-root --out-dir /path/to/new-threshold-report
```

Threshold-cost reports read verified snapshots and take cumulative core-hours at the first checkpoint reaching MAE ≤ 5, 4, 3, 2, or 1. They do not interpolate or substitute later best errors. Means, sample standard deviations, and cost-saving rates are reported only when all five seeds reach the threshold. Incomplete cells show the number of seeds reaching it; missing successes are neither zero nor excluded to average only successful seeds. First attainment does not imply sustained attainment. Core-hours include initial sampling and exclude SAR training and agent overhead. Per-seed records are exported alongside figures.

Three-space publication curves consume verified snapshots from `replay_sampling_panels`:

```bash
uv run --project analysis --locked python -m analysis.sampling.publication_curves \
  --snapshot /path/to/snapshot.json --pool-pairs 1600 --out-dir /path/to/new-curves
```

To overlay only the intelligent curves from the three spaces on shared cost and
MAE axes, use an existing full-curve report and a new output directory:

```bash
uv run --project analysis --locked python -m analysis.sampling.intelligent_overlay \
  --report-dir /path/to/corrected-sampling-report --out-dir /path/to/new-overlay
```

The default `--cohort latest` uses the English intelligent policy; `historical`
selects the historical policy with its recorded recovery. The renderer verifies
the source curve table against the report inventory and copies its means, sample
SDs, and seed coverage without recomputing them. Curves retain absolute CPU cost
domains and end at their observed endpoints. Exports include PNG/PDF/SVG/TIFF,
the plotted source table, a caption, and a provenance audit.

Set `--pool-pairs` to the number of substrate pairs in the experiment's full sampling pool. Dashed references show the mean final MAE of the five LHS seeds after exhausting the pool; they are empirical references, not pure computational error or theoretical lower bounds. Curves use means and sample SDs of the latest observed checkpoint at each shared cost, without extrapolation. Solid segments include five seeds; dotted segments have fewer seeds. Both combined and individual three-space figures use a full-canvas ratio of 4:1.5. Exports include editable SVG, PDF, 600 dpi PNG/TIFF, curve data, per-seed first-attainment costs, method references and adaptation notes, captions, and snapshot hashes.

Audit intelligent sampling routes with `python -m analysis.sampling.route_audit --snapshot /path/to/snapshot.json --out-dir /path/to/new-audit`. Include only decisions whose next-round outcomes are complete in the snapshot. Verify accepted responses, input hashes, selected IDs, and the next round's actual revealed results; replay both the current and previous formulas on the current pool. Initialization and controller-driven selection of all remaining candidates are not agent decisions. Stage statistics are averaged within each seed first, then equally across available seeds, retaining round and seed counts per stage. Late-stage statistics from partial trajectories must not be presented as complete five-seed results.

For a matched language-policy comparison, run `python -m analysis.sampling.language_comparison --plan /path/to/comparison-plan.json --out-dir reports/language-comparison/<report-id> --watch`. The `tricycle.language-comparison/v1` plan lists `experiments` with `project`, English `root` and `suite`, `historical_experiment`, and the `english_experiment_sha256` and `historical_experiment_sha256` bindings. Budgets come from the bound experiment configurations and must match. Keep new comparison plans and output directories under `reports/`, outside the experiments. The observer freezes historical evidence immediately, then waits for every English seed to become complete or blocked; without `--watch`, it checks once. It never submits, retries, or changes experiments. An external service may keep the observer running; `--poll-seconds` defaults to 60. Preserve explicitly configured historical report paths during recovery.

Outputs include immutable cohort snapshots, `status.json`, `paired-seeds.csv`, `budget-summary.csv`, `comparison.json`, and `REPORT.md`. Pair the same seed at each original budget using its latest affordable checkpoint within observed coverage, without extrapolation. Negative English-minus-Chinese GT MAE favors English. Partial cells show paired counts, and SD is omitted for one pair. A hash mismatch stops reporting rather than accepting changed evidence. Report language, narrative-limit, infrastructure, scheduling, and model-service differences explicitly; this comparison alone does not establish a causal language effect.

Reaction-collection analysis requires explicit `--ground-truth`, `--expected-pairs`, and at least one `--project NAME=EXPORT_DIR`. Counts come from inputs, not historical run defaults.

Result verification, training-input preparation, and fixed-asset indexing still use `python -m tricycle_sar results verify|prepare|assets`. Result packages contain scientific results and figures and reuse this directory's analysis implementation and environment. Experiment reports and figures belong in Git-ignored `reports/` or `artifacts/`, outside source commits.

For completed benchmarks, produce a fold-MAE boxplot with one point per fold:

```bash
uv run --project analysis --locked python -m analysis.sar boxplot \
  --run-dir /path/to/benchmark --prediction-dir /path/to/collected-predictions \
  --out-dir /path/to/empty-boxplot --xscale log --aspect-ratio 2 --width-inches 7.2
```

This entry point calls SAR `collect`, verifies frozen inputs, splits, complete OOF identities and targets, and recomputes metrics independently of changes to current execution backends. It preserves the run's original method bindings for audit. Predictions may use `predictions.csv` or the existing compact worker layout and must cover all five folds for every model.

Boxes show the interquartile range, center lines the median, and whiskers the extreme observations within 1.5 IQR; every fold is plotted as a point. Defaults match GT distribution figures: blue-purple fill, Arial, thin dark axes, no grid, and short titles. The MAE axis is logarithmic and the full canvas is 2:1, without tight cropping. Full statistical definitions are saved to `figure-caption.txt`. Each box is annotated to the right of its rightmost fold point with the mean ± sample SD (ddof=1) of the five raw MAEs; exact values are exported separately.

A logarithmic axis changes display only; boxes, means, and sample SDs are calculated from raw MAE. Zero values must not be shifted or deleted; explicitly choose `--xscale linear` instead. Exports also include per-fold metrics, input hashes, PNG/PDF/SVG/TIFF, 600 dpi rasters, and editable vector text. This analysis does not change submitted training protocols.

Portable replay result packages can be rebuilt with
`python -m analysis.sampling.published_report --result-dir /path/to/package --out-dir /path/to/new-analysis`.
This verifies all path-level predictions and acquisition costs before producing
paired English/Chinese curves and budget tables. See
[reproducible result packages](../docs/reproducible-results.md) for export,
verification, target precision, and scientific-versus-delivery identity semantics.

Add `--full-curves` to `analysis.sampling.published_report` to render both the
latest English and historical intelligent policies against shared baselines,
including three-space/individual curves, residual panels and threshold-cost
tables. Packages produced by `tricycle_sampling.replay.published reaccount` use
their revised realized-cost pools; original acquisition priors and decisions
remain unchanged. Costs with missing file contributions sum known CPU time and
retain coverage metadata. See [retrospective CPU accounting](../docs/reproducible-results.md#retrospective-cpu-accounting).

Matched-model regression trajectories can be plotted from verified compact worker
results with `python -m analysis.sampling.regression_trajectories --results
/path/to/results ... --out-dir /path/to/new-report --title 'Sampling trajectories'`
in the locked analysis environment. It verifies predictions, costs and label
chronology through the sampling runtime API, and checks shared evaluation inputs
and paired initialization before rendering MAE and RMSE against attempted pairs
and cumulative pair cost. Thin lines retain individual seeds; bold means and
sample-SD bands use the latest affordable checkpoints only within each method's
common seed coverage, without interpolation or extrapolation. Exports include
PNG/PDF/SVG, raw checkpoints, aggregate values, endpoint statistics and provenance.
Use an explicit title identifying synthetic data when rendering smoke runs.

To overlay the four regression baselines with the latest English intelligent
sampling policy in the DPA-finetuned space, use
`python -m analysis.sampling.regression_comparison --baseline-report
/path/to/regression-report --sampling-package /path/to/published-sampling
--out-dir /path/to/new-comparison` in the locked analysis environment. The renderer
checks frozen report hashes, verifies the published metrics and costs, and checks
GT identities, original labels and zero-shot cost-table consistency. It applies
the same five-seed, latest-affordable-checkpoint aggregation to all methods and
labels their different spaces. The comparison retains original metric precision
and reports its effect; it does not isolate acquisition strategy from model or
proxy-space differences.
The combined GT-error/cost figure uses the established compact Arial style with
no grid, a logarithmic MAE axis (ticks 0.5, 1, 2, 4, 8), and editable vector text.
Means and sample SD remain on the original MAE scale. PNG and TIFF exports use
600 dpi; SVG and PDF are also included.

`analysis.sampling.regression_package` exports the mixed regression/intelligent
comparison as a portable observation and figure package. See
[reproducible results](../docs/reproducible-results.md#mixed-sar-regression-baseline-figure-packages)
for inputs and the standalone verify/redraw commands. Scientific extraction and
validation live in `tricycle_sampling.regression_results`; the one canonical
standalone renderer is `analysis.sampling.regression_figure` and is also used by
the in-repository comparison command.
