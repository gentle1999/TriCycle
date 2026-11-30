---
name: bohr-da-campaign-submit
description: "Prepare, smoke, submit, download, and validate Bohr Diels–Alder guess-generation and GPU DPA-Berny batches from a frozen campaign."
---

# Submit Diels–Alder campaign work on Bohr

Use the [current campaign resource binding](../../../configs/da-v16-current-resources.toml) to identify the frozen substrate tables, selected pairs, mapped routes, training checkpoint, and DPA weights. Verify the referenced manifests and SHA-256 values before preparing new input. Keep source revisions, image, machine type, model, concurrency, and scientific parameters in each task request and run receipt, not in this skill. The [acquisition handoff](../../../docs/zinc-initial-rits-acquisition.md#executable-batch-handoff) describes selection, route reuse, initial-guess generation, and one-guess-per-route export.

From the repository root, run `uv run python tools/verify_da_campaign_resources.py` before copying any of these assets into a Bohr request.

## Two separate batch stages

1. Reconcile exact stereo-aware route identities against previously accepted DPA geometries. Generate guesses only for the remaining routes. Use the guess-generation branch selected by the request: native RitS inference or product-backward generation. Preserve its model, conformer ranking, atom mapping, and chemistry parameters. A generation worker may cover a partition of routes, but each exported route has one selected guess. Download generation outputs and validate the handoff before DPA preparation.
2. Prepare DPA optimization inputs with `dpa-berny.prepare` from the selected XYZ files. Use `engine="dpa"`, a GPU machine, the bound DPA model, and the request's tested worker concurrency. The Gaussian optimizer does not make this a CPU-only task. Read [DPA preparation](../dpa-berny-prepare/SKILL.md) for the mapped-XYZ and device contract. Keep the selected job group and worker count in the request; use a new group only when the campaign requires one.
3. Run a representative GPU smoke through the same image and request protocol. Verify CUDA device evidence, actual DPA energy/gradient requests, optimizer output, atom-map order, and task summaries. A completed Bohr worker with failed internal tasks is not a successful smoke.
4. Review `batch.toml`, `tasks.tsv`, `submit-plan.tsv`, result selectors, and resource assignments. Submit the prepared run through [Bohr batch submission](../bohr-batch-submit/SKILL.md), then use status, watch, and download on that same run. Download each worker's selected results and validate task-level outcomes; retain failed tasks in the ledger for an audited rescue or later acquisition decision.

For interrupted submission, inspect public Bohr IDs in `run.toml` and `submit-results.tsv` before resuming. Never reconstruct a submitted run under a new ID merely because a status query or download failed. For stopped Gaussian/ORCA substrate batches, follow the [hybrid recovery contract](../../../packages/tricycle-reactionopt/README.md#hybrid-pbs-and-bohr-substrate-campaign), which preserves accepted Gaussian work and tests ORCA in a small smoke before continuation.

The DPA outputs are approximate TS geometries for RitS cold start. They are not validated DFT transition states; formal TS acceptance requires the separately selected DFT protocol and exactly one imaginary frequency. Do not replace a failed DPA result with a CPU calculation or relax the validation gate to fill coverage.
