---
name: dpa-berny-prepare
description: "Prepare local DPA-Berny or Gaussian worker inputs from a TOML request without remote submission."
---

# Prepare DPA-Berny/Gaussian Inputs

Use `xyz_patterns`, `workers`, `engine`, and either DPA `model_path` or Gaussian `functional` / `basis`; the output field is `out_dir`. Unknown fields and old aliases are errors.

`worker_assignment="balanced"` distributes sorted XYZ files round-robin across workers, with file counts differing by at most one. The default `hash` preserves path-based assignment. Use balanced assignment when repartitioning a selected subset; review `submit-plan.tsv` for empty workers before submission.

For a DPA worker that should process several geometries at once, set `gaussian_concurrency` after a representative GPU smoke check. This starts one DPA service and one serial Gaussian shard per slot within each worker; every service has its own local port, log, and GPU process. The default remains one slot. Keep the selected model, geometry constraints, and Gaussian settings fixed when comparing throughput.

An XYZ second line containing `rxn_smiles=<mapped reactants>>products>` or the bare mapped reaction is used verbatim as the task comment (without the optional `rxn_smiles=` prefix). The preparer checks that atom maps match the XYZ atom order and derives newly formed bond indices for the initial constrained optimization. Ordinary numeric bond-pair XYZ comments remain supported.

`engine="dpa"` requires GPU `machine_type`; `engine="gaussian"` requires CPU. Check the explicit configuration or actual `BOHR_MACHINE_TYPE`, without overriding resources through extra CLI arguments. DPA-Berny energy/gradients come from a GPU model service, so a GPU node is required even when the Gaussian optimizer uses CPU.

```bash
uv run --package tricycle-agent tricycle-agent run \
  dpa-berny.prepare request.toml --run-id <id> --run-dir 'runs/<date>/<timestamp>/<id>'
```

This creates local inputs and `batch.toml` only. Review `.gjf`, `tasks.tsv`, and `submit-plan.tsv` before `bohr.batch.submit`.

DPA smoke acceptance checks CUDA evidence in `results/dpa-device.json`, actual service GPU use, energy/gradient requests, and optimization results. CPU completion is not a pass. Investigate environment/node failures after CUDA preflight; do not rerun on CPU to pass. See the [package guide](../../../packages/tricycle-bohrsubmit/README.md).

For the local DPA service, the delivered worker clears inherited HTTP proxies and assigns each service a local port because the image's default port can collide across parallel jobs. A CUDA pass alone does not prove the Gaussian-to-DPA calls work. If startup fails, inspect `server.log` or `server-<slot>.log` for port binding and the corresponding worker or slot log for the selected port and retry outcome. Even if Bohr reports a completed job, check `results/g16-summary.tsv` and both optimization stages in the Gaussian log when task failures are allowed.

Newly staged workers keep per-task output in `slot-N.log`; `worker.log` contains worker-level status and a 30-second worker-wide heartbeat aggregates all slots into `completed`, `total`, `percent`, `ok`, `failed`, `active`, and `remaining` file counts; it also emits a final summary. `results/g16-current-N.txt` identifies each slot's current file, while `results/g16-summary-N.tsv` holds completed file outcomes. For running jobs, use Bohrium's job-detail real-time files or Web Shell if `bohr job log` has no downloadable files. A running status alone does not establish task-level progress. Existing remote workers keep the logging script staged at their original submission.

## Failure recovery and boundaries

This capability neither submits remotely nor modifies existing runs. Correct invalid XYZ, engine, or model parameters in TOML, then prepare a new empty `run-dir`; preserve failed directories for diagnosis.

QM worker inputs are kept directly under the prepared run's worker directories. DPA/Gaussian preparation and rescue do not publish to `artifacts/task-assets`; that store is reserved for model-task inputs. Submission uploads each worker's run-local input directory after transfer validation.
