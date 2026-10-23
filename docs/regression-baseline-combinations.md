# Literature regression model and acquisition combinations

These opt-in combinations train their own SAR model on continuous
`G_T_activate` (kcal/mol). They are adaptations of the cited methods, not exact
reproductions of the original yield/success tasks. They do not change the
existing five-method RxnResid comparison or resume its frozen runs.

| Strategy ID | SAR implementation | Acquisition |
| --- | --- | --- |
| `neves-regression-rbmal` | BEE enriched BERT, scalar MSE regression, MC dropout | Hierarchical ene/diene RBMAL |
| `minot-regression-bald` | Explicit-H 512-bit ECFP4 per substrate, ordered ene/diene concatenation, XGBoost regression ensemble | Continuous Gaussian-mixture information gain |
| `souza-regression-kb` | Radius-4 chiral 2048-bit product-minus-reactant Morgan fingerprint plus provided substrate DFT descriptors; 500-tree RF | Diene-block uncertainty and actual RF-refit Kriging Believer |
| `chemprop-cgr-bald` | Native Chemprop `REAC_DIFF` CGR ensemble | Same continuous Gaussian-mixture information gain |
| `chemprop-cgr-kb` | Same native Chemprop CGR ensemble | Same diene-block uncertainty and actual ensemble-refit Kriging Believer |

`tricycle_sar.literature_data`, `literature_models`, `bee_regression` and `chemprop_regression` own
model inputs and fitting. `tricycle_sampling.regression` owns acquisition;
`regression_round` composes one worker round. All five strategies are registered
in `SamplingPlugin`. Grouped KB needs an injected model refit session; its default registration
fails clearly without one. The combined round supplies that session.

## Inputs and identity

Copy the [configuration examples](../configs/sampling-baselines) and replace
their paths. Relative paths resolve against the request's directory.

- `revealed_csv`: native `path_id,ene_id,diene_id,rxn_smiles,G_T_activate`.
  Every label must be valid and finite.
- `pool_csv`: the same identities/structures, with the target column absent
  or empty. A populated candidate target is rejected rather than ignored.
- `substrates_csv`: `role,substrate_id,smiles`, with role `ene` or `diene`.
  This explicitly binds substrate identity; component order in mapped reaction
  SMILES is never used to guess roles.
- Souza additionally requires `descriptors_csv`, containing only
  `role,substrate_id,dft_*` columns, and a nonempty `descriptor_protocol`.
  Supply only independently available substrate properties. Missing vectors
  fail; there is no fingerprint-only fallback, imputation or automatic feature
  substitution.
- BEE requires local `config.json`, `vocab.txt`, `pytorch_model.bin` and their
  hashes. No training entry point downloads weights. The source manifest
  [`literature-regression.json`](../packages/tricycle-sar/src/tricycle_sar/assets/literature-regression.json)
  identifies the public asset location and inspected author revisions.

Path IDs must be unique. Revealed and candidate pairs must be disjoint, because
the acquisition unit is a complete substrate pair. Every native path stays in
training; targets are never averaged, minimized or deduplicated. Selected pair
IDs are JSON arrays `[ene_id,diene_id]` serialized without spaces, avoiding
separator collisions. The published `selection.json` expands selected pairs to
all their candidate path IDs.

The caller owns the frozen candidate-space definition and confirmation that all
eligible paths are present. This entry point cannot infer missing paths from a
CSV. It does not query the reaction database or calculate labels.

Minot's substrate-only features cannot distinguish multiple paths with identical
reactants. Those rows still contribute separately to regression loss. BEE and
Souza can distinguish product structures but cannot distinguish geometrical
paths with identical encoded reactions. No TS-derived feature is introduced.

## Prepare and run one Bohr round

Formal model training uses the existing SAR/Bohr lifecycle. `bee`, `minot_xgb`,
`souza_rf` and `chemprop_cgr_ensemble` are registered in the single SAR catalog. List them with
`python -m tricycle_sar list --workflow regression-round`; the default list
continues to describe the eleven fold-benchmark models. Round backends require
the round request rather than the dataset/fold `ModelBackend.prepare` interface.

The caller supplies the acquisition kernel, while SAR retains environment
initialization, stage supervision, input hash checking, launch and result
collection. Sampling's `prepare_round` uses `stage_protocol_bundle`,
`write_bohr_request` and content-addressed `freeze`. It submits nothing itself.
All temporary KB refits execute in the same Bohr worker as their main fit.

All combinations, seeds and rounds in one experiment share one persistent Bohr
job group. Create it once at the suite level and record its public ID in the
shared `group.toml`. Subsequent preparations supply that configuration without
`--job-group-name`; supplying a new group name clears the existing group ID and
requests another group. Equal group names alone do not ensure reuse.
Concurrent submission requires a shared lock and durable group receipt.
Local metadata edits cannot migrate jobs that were already submitted.

When remote package downloads are unreliable, `prepare --wheelhouse /path/to/wheels`
ships explicitly supplied wheels as hashed inputs. The shared initializer uses
`--no-index --find-links` while retaining the original dependency requirements
and base environment. Supply compatible wheels for every missing dependency;
missing packages fail without network fallback. Initialization records wheel
hashes and actual installed versions. This changes transport, not model settings.

```bash
uv run --all-packages tricycle-agent regression-baseline plan \
  --request /path/to/minot-regression-bald.toml
uv run --all-packages tricycle-agent regression-baseline prepare \
  --request /path/to/minot-regression-bald.toml \
  --group-config /path/to/shared-existing-bohr-group.toml \
  --out-dir /path/to/new-task-owned-preparation
uv run --all-packages tricycle-agent run bohr.batch.prepare \
  /path/to/new-task-owned-preparation/bohr-round.toml \
  --run-id baseline-round --run-dir /path/to/new-batch
# Inspect the prepared request, then submit within the user's authorization.
uv run --all-packages tricycle-agent resume --run-dir /path/to/new-batch --live
```

Continue status and download through the recorded `resume.next_action`, using
the existing Bohr skills and gateway. Do not blindly repeat a submission.
The default successful download contains one `worker.log` and four files directly
under `results/`:

| File | Contents |
| --- | --- |
| `predictions.csv` | Native path identities, predicted barriers, member standard deviations |
| `selection.json` | Selected pair/path IDs and acquisition scores or sequential KB history |
| `status.csv` | Completion/failure, exit code, initialization retry count and recovery action |
| `run.json` | Request, input/source bindings, model/environment metadata and hashes of published files |

`selection.json` is the sole published list of selected paths. Candidate payloads,
ensemble member predictions and structural reference fingerprints are not copied
into default results. Scores and KB pseudo-label history remain available for
auditing. Unlabeled pool predictions have no evaluation metrics.

Pass `prepare --retain-checkpoint` to include the final true-label model
(`model.pt` or `model.joblib`), or `--retain-diagnostics` to include installation/
stage diagnostics and the internal acquisition inputs/full selection records.
Both default to false. Failures automatically retain available diagnostics,
including result-validation failures. Missing requested checkpoints are errors.
The publication manifest hashes only files actually retained. The worker's
temporary training workspace is separate from the published result.

Download selectors remain `worker.log,results`, excluding environments and
uploaded source/weights. Existing smoke records and historical downloads are
immutable; storage validation or republishing uses a new destination.
For offline recollection of downloaded worker outputs, SAR's
`literature_outputs.collect_round(..., pool_csv=local_pool)` accepts an explicit
relocated pool only when its SHA256 matches the original run's input binding.
It preserves the original request and records the original round-record hash.

The domain CLI `python -m tricycle_sampling.regression_round plan|run` is the
worker entry point and also supports isolated developer verification. Its local
execution is not a substitute for a real Bohr smoke test. For such diagnostics,
optional dependencies are available with `uv sync --all-packages --extra regression`.
That extra covers the BEE/tree adaptations; CGR uses the packaged Chemprop source
and its existing SAR environment recipe, rather than an independently resolved
PyPI Chemprop installation.
Planning reads local inputs and validates identities, label isolation, asset
hashes and parameters; it imports no ML libraries, trains nothing and makes no
network requests. Bohr tree models use CPU; BEE and Chemprop require CUDA and
inherits the configured image's Torch/CUDA without reinstallation. Dependencies
and images come from the catalog and environment recipes. These are adaptation
configurations, not a claim to reproduce the paper's exact training environment.

Use a new task-owned directory for each round under the normal run-record
layout. Existing outputs are never overwritten. `run.json` records input/source
hashes, the full request, source citations/revisions, actual package versions,
model parameters, output hashes and completion/failure. `predictions.csv` contains
per-path means and member standard deviations; these are model disagreement
statistics, not calibrated total predictive variances. `selection.json` records
scores or sequential batch steps. Optional model checkpoints retain true-label fits only.
The checkpoints are execution evidence, not yet a standalone inference CLI.

After the oracle returns, the caller creates the next revealed/pool partition
and prepares another Bohr round. Every round trains on cumulative revealed labels
from the configured initialization. The existing autonomous RxnResid replay
controller remains separate; these combinations use the explicit round-request
interface and the shared Bohr job lifecycle.

## Matched-model sampling trajectories

`tricycle-agent regression-trajectory plan|prepare --request <trajectory.toml>`
runs a closed-pool replay with the selected combination's own model. Preparation
accepts the same group, wheelhouse and runtime options as a single round.
It produces `bohr-round.toml` for the shared batch lifecycle. All sequential
fits execute inside one Bohr worker; no local training is used for acceptance.
The existing RxnResid replay protocol is independent.

The [trajectory request](../configs/sampling-baselines/regression-trajectory.toml)
references a normal `round_request` and adds:

- `oracle_csv`: complete universe with true labels available only after selection.
- `evaluation_csv`: fixed full-universe labels, used only to compute metrics.
  Its identities and structures must match the oracle exactly. This is a
  full-space diagnostic with increasing training overlap, not a held-out test.
- `costs_csv`: one row per pair, `ene_id,diene_id,core_hours`; complete, unique,
  finite nonnegative values. `cost_provenance` must describe their source.
  Synthetic costs must be explicitly identified.
- `evaluation_points`: number of train/evaluate checkpoints, at least two.

Each point refits from the configured initialization on cumulative oracle
labels, predicts the fixed evaluation set without passing its targets to the
model, then acquires pairs for the next point. The final point acquires nothing.
The x-coordinate counts the labels already available to the current fit,
including initialization. Pair costs are counted once even for multiple paths;
SAR runtime is a separate diagnostic. Exhaustion ends after the final refit.
If a complete grouped-KB block cannot fit and acquisition makes no progress, the
trajectory fails with preserved evidence; it never silently truncates a block.

Successful results contain only `records.sqlite`, `checkpoints.csv`, `status.csv`
and `run.json`, plus the worker's log. The ledger stores each round's compact
selection, model predictions and provenance, exact revealed/pool partitions,
fixed evaluation predictions and checkpoints. True oracle/evaluation inputs
are retained once. Weights, full ensemble predictions and training temporaries
are not published. Failed jobs retain the last closed snapshot and diagnostics;
automatic continuation inside a partially completed trajectory is not provided.

```bash
uv run --all-packages python -m tricycle_sampling.regression_trajectory verify \
  --out-dir /path/to/downloaded/results
```

Verification works independently of remote temporary paths: it checks hashes,
cumulative label chronology, absence of pool targets, pair/path expansion,
fixed prediction coverage, recomputed errors and current-fit cumulative costs.
`checkpoints.csv` exposes `variant,seed,round_index,sampled_pairs,sampled_paths,
cost,mae,rmse,bias,n_gt,sar_seconds`. Offline curves belong in `analysis/` and
consume verified results; single-seed smoke curves do not establish performance.

Render the synthetic smoke curves in the separate analysis environment:

```bash
uv run --project analysis --locked python -m analysis.sampling.regression_trajectories \
  --results /path/to/bee/results /path/to/minot/results /path/to/souza/results \
  --out-dir /path/to/new-report
```

This smoke renderer verifies each source and exports combined checkpoints,
source hashes and PNG/SVG curves with explicit synthetic-data caveats.

### Historical replay with failed calculations

For an established calculation space, set `replay_mode = "historical-label-replay"`
and provide `candidates_csv` and `initial_pairs_csv` in the trajectory request.
The former contains the complete pre-calculation structural enumeration with
empty targets; the latter contains unique `ene_id,diene_id` rows for every
initially attempted pair, including failures. The round's pool must exactly
match the unattempted prior structures. Its revealed table must contain all
available oracle paths for the initial pairs.

The oracle may cover only a subset of candidate pairs and use different native
path identities from the prior enumeration. After each acquisition, all available
native oracle paths for selected pairs enter training. A selected pair without
an oracle label leaves the pool, incurs its recorded cost, and adds no training
row. No failure label, imputation, GT label, or discarded successful path is
introduced. Evaluation uses independent native GT paths covering the same full
pair space; these path IDs need not match either the oracle or enumeration.

Set `sampling_seed` to identify the frozen initial draw independently of the
round request's model `seed`. The five initial draws can therefore share fixed
model initialization and deterministic tie handling. Checkpoints add
`labeled_pairs` and `failed_pairs`; `sampled_pairs` counts attempts, while
`sampled_paths` counts available training labels. Costs cover every attempted
pair, including failures. All source tables remain hash-bound in the compact
ledger, and the verifier independently reconstructs each partition, cost, and
GT metric. The existing closed-pool mode remains the default and retains its
strict same-path identity checks.

## Scientific adaptations

### Chemprop CGR: two additional combinations

These are user-requested engineering comparisons, not original Minot or Souza
models. Both use the same packaged upstream Chemprop source, environment recipe,
GPU policy and shared worker as the existing `chemprop_cgr` SAR backend. Source
revision and archive hash remain in the catalog/environment recipe.

The native model uses `REAC_DIFF`, V2 atom features, bond message passing,
normalized sum aggregation (100), ReLU, scalar MSE and float32. Default architecture
matches the existing standard candidate: hidden dimensions 300, depth 3,
one FFN hidden layer, dropout zero, no batch normalization. Default training uses
100 epochs, warmup 2, batch size 64, four loader workers and learning rates
0.0001/0.001/0.0001. Ten independently initialized members use seeds
`(seed + member_index) mod 2**32`; predictions and uncertainty are computed after
each member's training-only target standardization is inverted. Seeded fitting
uses the native deterministic Trainer setting and upstream Lightning prediction
compatibility arguments.

The active-learning adaptation trains every revealed path to the final configured
epoch from initialization. It does not perform benchmark validation selection,
early stopping or HPO, and never selects checkpoints using oracle/evaluation
labels. `drop_last=False` preserves all paths, including singleton final batches.
These choices are recorded explicitly in each round's model record.

`model.member_workers` controls independent training processes sharing the
assigned GPU; omitted requests retain serial fitting. Training children use
`spawn`, reset the established member seed before each fit, and return native
CPU checkpoints through bytes. The parent restores them with Chemprop's native
loader and reduces predictions in seed order. One bounded pool is reused across
the OOF folds and final ensemble; folds and KB pseudo-label updates remain
sequential. The original DataLoader start method and `num_workers` are preserved,
including inside spawned training processes. The execution record reports
worker PIDs, member-fit count, elapsed fit time and the largest measured child
CUDA allocation. Result defaults remain compact.

Before replacing an established run, compare real serial/concurrent Bohr rounds
with identical data, model settings and acquisition budgets. Require identical
predictions, residual scales and selections plus measured stage-time improvement.
Include a KB case that actually refits on temporary labels. Measure GPU memory
and CPU contention before increasing concurrency; more processes are not
automatically faster.

CGR requires uniquely mapped positive atom IDs, conserved elements/mappings
between reactants and products, and an empty agents field (`reactants>>products`).
Validation rejects unmapped or inconsistent reactions before fitting; it never
invents production atom mappings. This atom-conservation check is scoped to
the current barrier dataset. As with the other structure-only models, identical
reaction graphs do not distinguish geometry-only paths, but every path target
still participates in the loss.

`chemprop-cgr-bald` keeps the existing quadrature-based continuous BALD, route
averaging and fixed top-k pair ranking. Each round estimates its common Gaussian
width from revealed-only pair-grouped OOF ensemble RMSE (five folds by default).
Each calibration fold fits its scaler and all ensemble members using only that
fold's training paths. The final ensemble then refits all revealed paths.
This width is empirical prediction error, not physical aleatoric noise.

`chemprop-cgr-kb` keeps diene blocks, route-weighted block standard deviations,
whole-block pair budgets and actual sequential refits. It replaces tree spread
with ensemble spread. After selecting a block, it appends each route's ensemble
mean to a temporary dataset and reinitializes the same ensemble before scoring
the next block. The saved true-label model and permanent revealed rows remain
unchanged. It does not run OOF calibration. Each refit includes all earlier
pseudo-labeled blocks in the current batch.

Use the two [CGR request examples](../configs/sampling-baselines) with either
the round or trajectory interface. Default compact outputs and independent
trajectory verification are identical to the other combinations.

### Minot: continuous BALD approximation

Keep the prospective shared-hyperparameter search space, ten members and
100 TPE trials by default. Replace classification loss/MCC with squared error
and MSE selection. Use five-fold pair-grouped CV on revealed data only instead
of class stratification. Keep optimized parameters for the final ensemble;
do not reproduce the public CLI's overwrite or probability/log-probability
inconsistency. Seed derivation and CV shuffling are explicit and deterministic.

`model.member_workers` controls concurrent independent ensemble fits (default
one for requests that omit it); `model.n_jobs` controls XGBoost threads per
member. Use a positive thread count or `-1` for all CPUs available to XGBoost.
For `n_jobs=-1`, use one member worker to avoid nested all-core contention.
Prepare with `--cpu-threads` equal to the allocated CPU core budget; this sets
the shared worker's OpenMP ceiling. Without it, the existing worker ceiling of
one can constrain XGBoost even when its own `n_jobs` is `-1`. The Python
preparation APIs expose the same `cpu_threads` keyword.
For positive values, provision at least their product in CPU cores. TPE trials and CV folds remain
sequential, and all members finish before predictions are averaged in seed
order. The same execution policy applies to OOF calibration and the final fit.
The model record includes effective concurrency. Validate serial/parallel
predictions and acquisition on real Bohr inputs when changing this policy.
Compare both initial and later cumulative datasets before choosing between
member concurrency and native XGBoost threading.

Each member supplies a mean `mu_m(x)`. A common positive scale `s` is the OOF
RMSE on revealed data after hyperparameter selection, bounded by the configured
floor. It is an empirical residual width, not an independently validated noise
estimate; tuning and width estimation reuse the training folds. Define
`p_m(y|x) = Normal(mu_m(x), s²)` and calculate
`H(mean_m p_m) - mean_m H(p_m)` in nats using Gauss-Hermite quadrature.
The score is mutual information with the discrete ensemble member, an
approximation to the Bayesian parameter information. It is not simply variance.
The acquisition records the quadrature order and scale.

Pair scores average native-route information; fixed top-k uses ascending pair
ID to break ties. No KB, within-batch refitting or extra diversity reranking is
inserted. The paper's downstream geometric GNN is excluded.

### Neves: BEE regression and RBMAL

The modern port preserves additive word, position, segment and equivalents
embeddings before LayerNorm, BERT encoder/pooler, dropout and a scalar output.
It accepts the public author checkpoint and validates all encoder/enrichment
keys. Only a missing task head and MLM-absent pooler may be initialized; these
keys are recorded. Other missing/unexpected keys fail. Target standardization
uses training labels only and is inverted before uncertainty/selection.

The public USPTO checkpoint differs from the unavailable industrial success
model. The fixed-epoch AdamW/MSE fine-tuning configuration is explicit; it does
not claim the paper's OOD early-stopping procedure. MC dropout is a new
regression uncertainty adaptation. Predictive draws retain dropout at inference
while other modules remain in evaluation mode.

`unavailable-zero` explicitly sets segment/enrichment IDs to zero when the
dataset supplies no experimental condition encoding; it preserves the embedding
layer without inventing equivalents. `provided` requires `enrichment_json`
covering all path IDs. Each entry has `token_type_ids` and `equivalents_ids`
aligned to the canonical unmapped reaction's SMILES tokens including CLS/SEP.
Lengths and vocabulary bounds are checked. The encoder uses the author's SMILES
token pattern, including a single `>>` token. Long sequences fail instead of
being silently truncated; unseen tokens use the checkpoint vocabulary's UNK.

Mean route MC-dropout standard deviations become fixed-pool midrank percentiles.
The structural weight is `|U|/(|U|+|D|)` on pair counts, frozen within a batch.
The hierarchy chooses an ene, then up to `pairs_per_ene` dienes (default four).
It uses radius-4 ene/radius-3 diene 4096-bit fingerprints, maximum Tanimoto
similarity to labeled and batch-selected substrates, and updates structural
references after selections. There is no experimental-condition level in DA.
The maximum-reference rule, reference update and percentile normalization are
declared operational adaptations where the paper does not fully specify an
executable regression rule.

### Souza: preserve RF and actual KB

Retain 500 trees, RF seed 42, population standard deviation across trees, and
product-minus-reactant **bit** fingerprints. Preserve within-batch refitting:
select the highest mean-standard-deviation diene block, temporarily append
predicted labels for every route, and refit before the next block. Temporary
labels stay inside the session; the saved main model has only real labels.

DFT descriptors specific to C-Br cleavage do not have automatic DA equivalents.
The request must document the supplied general substrate descriptors and their
calculation provenance. The code does not run new quantum calculations.

A block contains all remaining pairs sharing a diene across the supplied ene
panel. Its score averages native-route standard deviations, so multiroute pairs
have proportionately greater weight, matching row-wise block aggregation.
The budget counts pairs. If the highest-scoring block exceeds the remaining
budget, stop and report unused budget; never truncate it or skip to cheaper
blocks silently. RF parallelism changes execution resources, not tree count
or the fixed model seed.

## References

- [Neves et al.](https://doi.org/10.1038/s43588-026-01017-6);
  [BEE](https://github.com/PauloNeves-Git/BEE).
- [Minot et al.](https://doi.org/10.1038/s43588-026-01063-0);
  [author implementation](https://github.com/minotm/active-drug-discovery).
- [Souza et al.](https://doi.org/10.1021/jacs.5c02218);
  [author implementation](https://github.com/doyle-lab-ucla/XEC-novartis).
- [BALD information objective](https://arxiv.org/abs/1112.5745);
  [MC dropout](https://proceedings.mlr.press/v48/gal16.html).

### Whole-trajectory execution limit

`regression-trajectory prepare --training-timeout-seconds <seconds>` sets the
shared SAR training-stage wall-time limit for the entire trajectory, including
all fits, searches, inference, and acquisition rounds. The Python preparation
API accepts the same `training_timeout_seconds` keyword. This scheduling value
is written into the prepared Bohr task, independently of scientific requests.
`--max-run-time` remains the platform job limit in minutes and must also cover
environment initialization. If omitted, the existing SAR stage defaults remain
7,200 seconds for CPU and 86,400 seconds for GPU; a platform limit alone does
not extend the CPU stage limit. Choose an explicit trajectory limit from both
early and late checkpoint timings before submission.
