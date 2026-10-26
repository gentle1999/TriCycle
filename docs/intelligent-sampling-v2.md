# Intelligent sampling v2

`intelligent-v2` improves the **cost–MAE trajectory**: lower error at equal cost,
and lower cost to reach equal error. Every eligible pair is eventually attempted.
Target MAE, cost milestones and minimum marginal efficiency never terminate or
pause a scientifically valid trajectory. The controller changes acquisition
order within a fixed pair batch size. It does not claim that ordering
alone reduces the final chemistry cost when the same complete pool is attempted.

## Ownership and entry points

`tricycle_sampling.v2.contracts` owns strict evidence and policy contracts;
`estimates` owns revealed-only cost and gain models; `controller` owns deterministic
batch comparison; `session` owns transactional settlement and execution recovery.
`replay` prepares historical-data inputs, `worker` calls the shared SAR backend,
and `campaign` supervises five trajectories in one persistent Bohr job group.
The application only dispatches the local lifecycle CLI. Existing fixed-batch
sampling implementations and running experiment bindings are unchanged.

Local lifecycle commands:

```bash
tricycle-agent intelligent-sampling-v2 init --run-dir /absolute/task --policy policy.toml --input initial.json
tricycle-agent intelligent-sampling-v2 decide --run-dir /absolute/task --input snapshot.json
tricycle-agent intelligent-sampling-v2 reveal-costs --run-dir /absolute/task --input requested-pair-costs.csv
tricycle-agent intelligent-sampling-v2 observe --run-dir /absolute/task --input outcome.json
tricycle-agent intelligent-sampling-v2 recover-update --run-dir /absolute/task --input recovery.json
tricycle-agent intelligent-sampling-v2 status --run-dir /absolute/task
```

These commands never submit computations. `records.sqlite` stores frozen policy,
source hashes, role assignments, input evidence, decisions, costs and outcomes.
Duplicate identical settlements are idempotent; conflicting repeats are errors.
A pending action must be settled before another acquisition. Actual model-update
failures require recovery evidence; they are execution failures, not a scientific
pause or evidence that sampling has completed.

## Objective and batch selection

The single cardinality hyperparameter is `batch_size`: a positive integer, default
40, frozen for the trajectory. It counts newly attempted **input substrate pairs**,
not reaction paths, successful labels or training minibatches. At each acquisition,
the required size is `min(batch_size, remaining_candidates)`. Only pool exhaustion
permits a smaller last batch. Failed calculations still occupy their selected slots
and incur cost; they do not trigger extra hidden acquisitions within that round.

For candidate batches of that required size, compare signed expected path-weighted
MAE reduction divided by complete incremental cost. Singleton scores rank possible
starting points; singletons do not compete with full batches. Build proposals by
conditional marginal gain per marginal pair cost, accounting for redundancy, then
jointly simulate the best few full proposals and select the highest batch efficiency.
The proposal pool contains at least the required number of candidates, even if
`proposal_pool_size` is smaller. Marginal gains remain signed. Low or negative
marginals are recorded, but cannot leave a batch underfilled. `min_efficiency` is
a reporting landmark only.

Calibration uncertainty, insufficient monitoring precision and proximity to an
accuracy milestone affect diagnostics and gain estimates, never cardinality. If
the optional search reaches `max_decision_seconds`, fill all remaining batch slots
using the already computed singleton efficiency ranking, without duplicates; report
`rank_fill_count` and the time-limit diagnostic. Review at least one complete batch.
The elapsed-time target bounds optional search, not mandatory scoring/review or a
hard CPU deadline. No fallback switches to a one-pair action or cheapest-first order.

Every decision records `configured_batch_size`, `required_batch_size`, selected
IDs, complete cost quote, gain interval, marginal-efficiency diagnostics, reviewed
full alternatives and any rank-based fill. The local lifecycle verifies fixed
cardinality before persisting an action. Each settled batch causes the usual one
SAR update (or the established no-label reuse), followed by the next decision;
there is no per-pair model update inside a batch.

The gain estimator is a structural residual-correction surrogate, not an actual
hypothetical SAR refit. It combines frozen monitor residuals, model epistemic and
aleatoric uncertainty, structural similarity, pair success probability and partial
label yield. Joint simulations share outcome/noise within a pair. Sequential
influence attenuation represents batch redundancy. Observed versus predicted
monitor improvement calibrates the next round and widens uncertainty. Without a
monitor, the controller explicitly labels its score an uncalibrated reducible-
uncertainty transfer proxy. This is a fallback for the generic API, not the
configured DPA experiment.

Greedy one-step gain/cost is an approximation to improving the entire curve;
it is not a proof of globally optimal ordering or an accurate counterfactual.
Validate the scientific approximation in the submitted trajectories.

## Cost contract

Use the additional all-input `requested-pair-costs.csv`, field
`requested_total_core_hours`, bound to its file hash and database project ID.
It already includes failed optimization attempts, initialization and retries,
once per input substrate pair. Never add native reaction timing rows or convert
core-hours a second time. Trust every finite nonnegative reported number,
including explicit zero; completeness annotations do not exclude, inflate or
pause costs. Missing numeric values remain invalid input rather than zero.

Before selection, the cost estimator receives only structural/workload features
and previously revealed outcomes. It uses locally weighted, shrunk success/failure
lognormal mixtures and widens uncertainty for unfamiliar structures. The path
count is a prior enumeration workload estimate: an actual successful label yield
may exceed it. Partial-yield influence saturates at one, without discarding labels.
Batch upper estimates combine marginal tails conservatively without requiring
independence. They are model estimates, not execution-resource guarantees.

`Cost` records CPU core-hours, GPU hours and money separately. `cpu_primary`
optimizes the CPU axis and reports the other resources. `priced` requires explicit
positive conversions for every resource and a price basis. Heterogeneous units
are never directly added. `cost_milestone` is a reporting landmark, not a hard cap.
The batch quote includes chemistry, SAR updates and decision overhead. Revealed
SAR overhead updates the next quote; a fixed prior is used before such receipts
exist. The controller reports overhead-fraction diagnostics, rather than rejecting
all remaining candidates for exceeding them.

Receipts distinguish sampling, monitor labels, SAR update, gain estimation and
agent calls. An unused agent has an explicit zero receipt. The replay controller
runs deterministically and invokes no paid language-model agent. Decision CPU
uses thread CPU time to avoid charging other concurrently advancing seeds.
Remote SAR occupancy includes environment initialization, training, inference and
GT evaluation: allocated CPU cores and GPU count multiply launch-to-exit wall time.
This allocated-resource convention is recorded separately from the chemistry
ledger's reported CPU time. Platform queuing is not counted as occupied compute. Historical chemistry GPU
time and monetary tariffs are unavailable in this CPU-ledger experiment; GPU
receipts cover SAR execution only. This is not a measured all-resource total.

## Revealed-only feedback and optional offline evaluation

The feedback boundary is acquisition chronology, not label provenance: only
completed, paid and revealed calculations may supply labels, residuals, success
outcomes or actual costs to decision feedback. Unexplored candidates supply only
prospectively available structures and model predictions. DPA is the current
calculation-label source; no GT oracle is required for real acquisition.

The generic local contract requires disjoint sampling, monitoring and final-test
pair roles. Frozen monitoring targets, paths and structural features cannot change;
predictions change only through recorded model updates. All acquired monitor
labels are charged at initialization.

The configured historical DPA experiment uses **DPA development feedback and
isolated GT evaluation**. The GT dataset remains the original full fixed reaction
space; it can overlap training or monitoring substrates at a different label
quality. It is not an unseen-substrate holdout. GT labels, errors and metrics never
enter acquisition, calibration or cost fitting. GT metrics
are written only to evaluation outputs and trajectory points.

Historical replay preparation accepts `evaluate_gt` (boolean, default `true`
for the established evaluated replay). With `evaluate_gt = false`, preparation
does not read, hash, copy or stage the reference evaluation table. Bind
`target_space_sha256` to the reference prior-structure table hash in that mode.
Workers, collection, checkpoint reuse and continuation require no evaluation
files; trajectory points omit `gt_mae` rather than inventing a score. This remains
a historical oracle replay, not a new live chemistry execution adapter.

Monitoring pairs are drawn uniformly using seed `42 + trajectory_seed`, excluding
the original 40 initial pairs, before reading outcomes or costs. The planned count
is derived from the policy's monitor variance/effect-size assumptions. Those are
planning assumptions, not validated statistical guarantees. Failed monitor attempts
remain paid and revealed; available monitoring precision is reported. Successful
monitor pairs are therefore part of the already explored space before feedback;
they are not free labels from unselected candidates. This existing additional
initial acquisition remains explicitly charged and distinct from the reference
initial training set. Successful
monitor labels remain outside SAR training until the last pool update, when they
are released for the final model. No further acquisition uses that final in-sample
monitor error. There is no confirmation panel or target-attainment hypothesis test.

The first model trains from scratch on the original initial set. Later updates
reuse only that trajectory's previous checkpoint, following the same pinned SAR
backend, environment and model seed as the reference experiment. New preparation
resolves the shared SAR sampling training profile, with optional request `training`
overrides, and freezes it separately from `reference_training`. Match those recipes
when comparing acquisition strategies; an old reference is not evidence that the
new trajectory uses its training hyperparameters. Every selected pair is paid even when it yields no labels.
A batch without labels reuses the checkpoint, except the final update that releases
monitor labels. Initial model and monitoring costs are included from the first
trajectory point, making this extra information visible in comparisons.

For `R` eligible sampling pairs remaining after initialization and the separately
paid monitoring draw, there are `ceil(R / batch_size)` acquisition rounds. Including
the initial model, there are `1 + ceil(R / batch_size)` trajectory checkpoints.
Monitoring acquisition and release retain their existing protocol; `batch_size`
does not change the reference initial set, monitoring draw or SAR training batch size.
Consequently, a fixed 40-pair acquisition does not imply exactly 40 checkpoints
when a separate monitoring set has already been acquired.

## Replay preparation and operation

Provide a JSON request with exactly these fields:

- `reference_experiment`: absolute path to a verified existing `experiment.json`;
- `input_cost_ledger` and `input_cost_project_id`: additional all-input cost source;
- `experiment_id`: a new identity;
- `asset_store`: reusable content-addressed input/result storage;
- `resource_allocation`: explicit `cpu_cores` and `gpu_count` matching the frozen machine, used to charge actual launch-to-exit occupancy.

Provide a complete TOML policy using
[`configs/intelligent-sampling-v2.example.toml`](../configs/intelligent-sampling-v2.example.toml)
as a synthetic illustration. Production bindings must match the dataset, SAR
backend, structural schema and cost ledger. Numeric choices must be recorded as
experimental settings, not established optimum values.

```bash
python -m tricycle_sampling.v2.campaign prepare --run-dir /absolute/new-task --request request.json --policy policy.toml
python -m tricycle_sampling.v2.campaign watch --run-dir /absolute/new-task --once
# Only after user authorization to submit the experiment:
python -m tricycle_sampling.v2.campaign watch --run-dir /absolute/new-task --live --allow-submit --once
python -m tricycle_sampling.v2.campaign service-file --run-dir /absolute/new-task
```

Preparation stages five seeds locally, preserving the reference initial batches.
Submission and subsequent rounds share one durable job-group receipt; never
create a separate group per worker or round. The generated service specification
can keep the authorized campaign advancing. Bohr rescheduling follows the frozen
adapter policy. Ambiguous submission outcomes are reconciled before any retry;
partial failed-worker artifacts are preserved. Changing frozen data, source,
method or policy bindings requires a new experiment, not rewritten hashes.
The fixed-batch policy replaces `batch_sizes` and `max_unreliable_batch`; old
fields are rejected, not silently reinterpreted. Previously executed dynamic-batch
runs remain immutable historical evidence and cannot resume under the new policy.
Prepare a new run for fixed-batch execution; do not append its results to an old
trajectory or restart an old supervisor after changing source bindings.

## Evaluation

Compare MAE at common cost points, cost to reach preregistered error levels, and
area under the MAE–cost curve over the common observed cost interval. Use the
actual deployed model's MAE, including regressions, rather than silently replacing
it with an oracle best-so-far envelope. Do not extrapolate incomplete trajectories.
Report monitor-acquisition costs and CPU/GPU/decision overhead separately alongside
the main cost axis. To isolate acquisition ordering, match batch size, initial
sets, feedback access, proxy labels, SAR model and update protocol. Comparisons
with different proxy/model bindings measure the combined method. Previously
executed dynamic-batch trajectories are a separate protocol, not additional seeds
of this fixed-batch method.

Expected error reduction is motivated by
[Roy and McCallum](https://groups.csail.mit.edu/rrg/papers/icml01.pdf), but this
reaction-regression surrogate requires empirical validation. Reused monitoring
labels are development data; the risks described by
[Dwork et al.](https://papers.nips.cc/paper/5993-generalization-in-adaptive-data-analysis-and-holdout-reuse.pdf)
are why they cannot independently establish GT target attainment.
