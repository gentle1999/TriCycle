# Reproduce the frozen data and sampling studies

This repository commits executable procedures, requests, and the small GT
five-fold dataset. Larger frozen inputs, execution records, predictions,
figures, and eventual Zenodo packages stay outside Git. Keep the external input
directories intact when transferring them; use a
new output directory for every rerun. The requests select the current packaged
implementation, so a rerun records its actual source binding rather than
claiming bitwise identity with an earlier worker.

## Four database spaces

The four-space input is selected by
[`configs/frozen-sampling-space.toml`](../configs/frozen-sampling-space.toml):
ground truth for evaluation, and DPA-finetuned RitS, zero-shot RitS, and AutoDE
as candidate collections. The snapshot contains native exports, adapted
collections, and separate all-input-pair cost ledgers. Verify that frozen input
before using any of the downstream requests:

```bash
uv run --package tricycle-agent python -m tricycle_sampling.active_learning verify-frozen-db \
  --config configs/frozen-sampling-space.toml
```

To regenerate a space from the frozen **source export** and cost inputs, use the
snapshot's `audit/source-export` and `audit/input-pair-costs` directories as
inputs to `freeze-db`; write the new snapshot and pin outside the checkout's
maintained configuration. The live database export procedure and project
selection are in [`configs/database-sampling-pools.toml`](../configs/database-sampling-pools.toml)
and [frozen sampling spaces](frozen-sampling-space.md). A new live export is a
new input version, not a replay of the frozen one.

```bash
uv run --package tricycle-agent python -m tricycle_sampling.active_learning freeze-db \
  --root /path/to/frozen-space/audit/source-export \
  --input-cost-root /path/to/frozen-space/audit/input-pair-costs \
  --snapshot-id reproduced-space --output-root /path/to/new-snapshot \
  --pin-config /path/to/new-pin.toml
uv run --package tricycle-agent python -m tricycle_sampling.active_learning verify-frozen-db \
  --config /path/to/new-pin.toml
```

## Ground-truth grouped five-fold benchmark

The frozen [dataset](../data/gt-v5-fivefold/dataset.csv) and
[grouped split](../data/gt-v5-fivefold/splits.csv) are tracked in Git and shared
by two independent requests:
[ten non-RxnResid models](../configs/reproducibility/gt-v5-ten-model-fivefold.toml)
and [RxnResid alone](../configs/reproducibility/gt-v5-rxnresid-fivefold.toml).
Both reuse the existing grouped folds and current SAR protocol catalog;
RxnResid uses the package-owned fixed CV profile. Do not resplit or combine its
separate tuning run with the other models' task history.

```bash
uv run --all-packages python -m tricycle_sar benchmark prepare \
  --config configs/reproducibility/gt-v5-ten-model-fivefold.toml --run-dir /path/to/new-ten-model-run
uv run --all-packages python -m tricycle_sar benchmark check --run-dir /path/to/new-ten-model-run
uv run --all-packages python -m tricycle_sar benchmark prepare \
  --config configs/reproducibility/gt-v5-rxnresid-fivefold.toml --run-dir /path/to/new-rxnresid-run
uv run --all-packages python -m tricycle_sar benchmark check --run-dir /path/to/new-rxnresid-run
```

For execution, supply the fixed model assets required by the SAR catalog,
prepare requests using `python -m tricycle_sar requests --benchmark-run ...
--out-dir ... --group-config ...`, then follow the existing Bohr batch lifecycle
in [SAR five-fold benchmarks](../.agents/skills/sar-benchmark/SKILL.md).
Preparation and checking do not submit or train. Collect and publish only
completed five-fold predictions into ignored output directories.

## Intelligent sampling and regression baselines

The [v3 intelligent request](../configs/intelligent-sampling-v3.toml) binds the
frozen V5 DPA readiness file, five initial sets, prior structures, training
recipe, and separate GT evaluation. Its existing campaign controller can start
from those inputs:

```bash
uv run --package tricycle-agent python -m tricycle_sampling.replay.campaign prepare \
  --config configs/intelligent-sampling-v3.toml --run-dir /path/to/new-v3-run
```

The four regression-baseline combinations use the same frozen five-seed input
bundle but the zero-shot proxy oracle and their own fixed model protocols. They
are independent comparator trajectories, not an identical-learner ablation of
v3. Generate their 20 round/trajectory requests without copying historical run
records into Git:

```bash
uv run --all-packages python tools/materialize_v5_baseline_requests.py \
  --config configs/reproducibility/v5-baseline-inputs.toml \
  --out-dir /path/to/new-baseline-requests
uv run --all-packages tricycle-agent regression-trajectory plan \
  --request /path/to/new-baseline-requests/neves-regression-rbmal/seed-00/trajectory.toml
```

Apply `regression-trajectory plan` to every generated request, then prepare
each with an explicit `--group-config` and a fresh `--out-dir`. The
[regression-baseline procedure](../.agents/skills/regression-baseline/SKILL.md)
defines Bohr submission, collection, and independent trajectory verification.
The generator accepts `--input-root` and `--bee-assets` when a frozen bundle is
mounted elsewhere; the underlying model requests retain their existing asset
checks. Its templates preserve the established model, acquisition, seed, batch,
cost, and evaluation settings.

Do not place completed trajectories, worker logs, snapshots, figure data, or
their package inventory in Git. Retain them with the frozen inputs for a later
Zenodo deposit; cite the repository commit and the deposit together when
publishing the comparison.

To build the final five-method result figure from completed records, use the
verified four-baseline result package and the v3 campaign's five `records.sqlite`
ledgers. The renderer checks the common GT evaluation, all 1,000 observed
checkpoints, v3 evidence bindings, and the four published baseline curves. Its
output is a portable result package with a standalone `plot.py`, checkpoint and
curve tables, and PNG/SVG/PDF/TIFF figures:

```bash
uv run --project analysis --locked python -m analysis.sampling.v3_baseline_figure build \
  --baseline-report /path/to/four-baseline-result-package \
  --v3-run /path/to/v3-campaign/v3 \
  --v3-comparison /path/to/final-comparison.json \
  --out-dir /path/to/new-v3-four-baseline-package
uv run --project analysis --locked python /path/to/new-v3-four-baseline-package/plot.py \
  verify --package /path/to/new-v3-four-baseline-package
```

The figure compares complete methods: baselines use zero-shot RitS labels,
whereas v3 uses DPA-finetuned labels and a different learner. It must not be
described as an acquisition-only ablation. All curves stop at observed costs;
the grouped-KB baseline retains its incomplete pool coverage.
