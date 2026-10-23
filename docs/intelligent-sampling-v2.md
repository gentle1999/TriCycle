# Intelligent sampling v2

`intelligent-v2` improves the **cost–MAE trajectory**: lower error at equal cost,
and lower cost to reach equal error. Every eligible pair is eventually attempted.
Target MAE, cost milestones and minimum marginal efficiency never terminate or
pause a scientifically valid trajectory. The controller changes acquisition
order, batch size and thus model-update frequency. It does not claim that ordering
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

For each proposed batch, compare signed expected path-weighted MAE reduction
with its complete incremental cost. The controller scores all singletons, builds
greedy batches from a bounded high-value candidate pool, then simulates the best
few batch proposals. Available sizes include 1, 2, 4, 8, 16, 32 and 40. Redundant
candidates receive diminishing influence. Every appended candidate must pass a
marginal efficiency check; a large batch cannot hide low-value tail additions.

Calibration uncertainty and proximity to an accuracy milestone reduce the maximum
batch size. Poor calibration, low or negative predicted gains, passed milestones,
and decision-time limits do not produce a no-op: select the highest-efficiency
reviewed admissible batch and collect new evidence. Signed negative forecasts are
retained. There is no switch to cheapest-first completion. Optional search is
bounded; a fast score for every candidate and at least one review are mandatory.
The elapsed-time target therefore bounds optional work, not a hard CPU deadline.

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

## Monitoring and GT isolation

The generic local contract requires disjoint sampling, monitoring and final-test
pair roles. Frozen monitoring targets, paths and structural features cannot change;
predictions change only through recorded model updates. All acquired monitor
labels are charged at initialization.

The configured historical DPA experiment uses **DPA development feedback and
isolated GT evaluation**. The GT dataset remains the original full fixed reaction
space; it can overlap training or monitoring substrates at a different label
quality. It is not an unseen-substrate holdout. GT labels, errors and metrics never
enter acquisition, calibration, cost fitting or batch-size decisions. GT metrics
are written only to evaluation outputs and trajectory points.

Monitoring pairs are drawn uniformly using seed `42 + trajectory_seed`, excluding
the original 40 initial pairs, before reading outcomes or costs. The planned count
is derived from the policy's monitor variance/effect-size assumptions. Those are
planning assumptions, not validated statistical guarantees. Failed monitor attempts
remain paid and revealed; available monitoring precision is reported. Successful
monitor labels remain outside SAR training until the last pool update, when they
are released for the final model. No further acquisition uses that final in-sample
monitor error. There is no confirmation panel or target-attainment hypothesis test.

The first model trains from scratch on the original initial set. Later updates
reuse only that trajectory's previous checkpoint, following the same pinned SAR
backend, environment, training epochs, path batch size and model seed as the
reference experiment. Every selected pair is paid even when it yields no labels.
A batch without labels reuses the checkpoint, except the final update that releases
monitor labels. Initial model and monitoring costs are included from the first
trajectory point, making this extra information visible in comparisons.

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

## Evaluation

Compare MAE at common cost points, cost to reach preregistered error levels, and
area under the MAE–cost curve over the common observed cost interval. Use the
actual deployed model's MAE, including regressions, rather than silently replacing
it with an oracle best-so-far envelope. Do not extrapolate incomplete trajectories.
Report monitor-acquisition costs and CPU/GPU/decision overhead separately alongside
the main cost axis. Fixed-batch comparisons isolate acquisition ordering; full
trajectory comparisons include dynamic batching and update overhead.

Expected error reduction is motivated by
[Roy and McCallum](https://groups.csail.mit.edu/rrg/papers/icml01.pdf), but this
reaction-regression surrogate requires empirical validation. Reused monitoring
labels are development data; the risks described by
[Dwork et al.](https://papers.nips.cc/paper/5993-generalization-in-adaptive-data-analysis-and-holdout-reuse.pdf)
are why they cannot independently establish GT target attainment.
