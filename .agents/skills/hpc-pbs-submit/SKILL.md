---
name: hpc-pbs-submit
description: "Prepare, smoke, submit, monitor, and recover frozen substrate Gaussian/ORCA campaigns on the PBS supercomputer."
---

# Submit substrate calculations on PBS

Use this skill for the supercomputer side of a frozen ene/diene substrate campaign. The implementation belongs to `tricycle-reactionopt`; PBS commands and receipts are run records, not a second implementation. Read the [substrate QM operating guide](../../../packages/tricycle-reactionopt/README.md#pbs-substrate-quantum-chemistry-campaign) and the [current campaign resource binding](../../../configs/da-v16-current-resources.toml) before preparing new work. Verify each referenced manifest and selected table against its recorded SHA-256. A new run must bind the table order and its own package source hashes.

From the repository root, run `uv run python tools/verify_da_campaign_resources.py` to check the current frozen asset binding before preparing a new campaign run.

## Preparation and submission

1. Reconcile the selected identities with accepted historical Gaussian Opt+Freq and ORCA results. Prepare only missing or explicitly authorized rescue work; retain the original result and failure ledgers. Do not create duplicate tasks for an accepted conformer.
2. Use `tricycle_reactionopt.substrate_qm_staged` for a frozen campaign: one sampling job creates the retained guesses for a substrate; each Gaussian job handles one guess; each accepted Gaussian result gets one ORCA single-point job. Stage the bound `tricycle-core`, `tricycle-reactionopt`, and `tricycle-rits` package sources as described in the package guide. The older all-in-one `substrate_qm` batch path remains available when explicitly selected.
3. Prepare in a new task-owned run directory and inspect the generated task maps, source bindings, launchers, queue, and receipt paths. Run a small end-to-end ene/diene smoke before releasing bulk arrays. Sampling alone is not a passing chemistry smoke: check Gaussian termination, optimization, complete strictly positive frequencies, and accepted ORCA output.
4. From the designated PBS submit host, use the staged `submit-samples` and `plan-gaussian` commands, then `substrate_qm_waves prepare`, `start`, and periodic `tick` for rolling Gaussian submission. The wave controller releases the next chunk after fewer than 5% of the current chunk remain unfinished and the minimum age gate is met. Dependent gates submit ORCA after their Gaussian chunk completes. The original bulk-submission path is still supported.
5. Query PBS and the run's task/status/receipt files after every stage. Re-run an idempotent advance command only after checking its receipt. Record unresolved samples, Gaussian failures, imaginary frequencies, ORCA failures, and tasks still in the queue separately.

The bound launchers use local node scratch and reject cross-node allocations. For the established substrate protocol, Gaussian and ORCA each use 16 cores on one node; the low-priority `pool` queue and absence of an array slot limit are read from the prepared launcher, not silently imposed on another run. Preserve the selected method, environment, and acceptance gate. The [staged recovery](../../../packages/tricycle-reactionopt/README.md#split-pbs-execution-for-a-frozen-substrate-campaign) and imaginary-mode rescue paths require their own audited source and smoke; no failure is promoted to success by a changed criterion.

## Interrupted or hybrid work

Before replacing a queued array, distinguish queued from running elements. Preserve running elements and their receipts; cancel only the selected unstarted work after an allocation ledger proves that the replacement will not duplicate it. `substrate_qm_hybrid` may allocate whole unstarted chunks to Bohr, and `substrate_qm_waves` must consume the same allocation manifest for the PBS remainder. A stopped Bohr batch is recovered from downloaded, independently validated results, not from job status alone.

The skill does not grant permission to alter the chemistry protocol, terminate other users' work, change PBS queues, or reconfigure the scheduler. A platform failure remains in its run record while a new, explicitly bound recovery run is prepared.
