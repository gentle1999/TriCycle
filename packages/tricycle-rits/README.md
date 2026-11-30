# tricycle-rits

`tricycle-rits` builds auditable Bohr jobs for RitS training, fine-tuning, and inference, binding model source, revision, entry points, and protocol provenance. A shared injected Bohr adapter handles Bohr submission. For internal-network execution, a separate SSH protocol/gateway handles staging and job management; training runs in the user-specified Docker GPU container.

## Capabilities

`python -m tricycle_rits.dpa_corpus <request.toml>` assembles a route-aligned
RitS corpus from an accepted historical DPA export and downloaded DPA/Gaussian
worker outputs. The request binds source paths, hashes, worker/task counts, and
expected route outcomes. For successful GPU optimizations, the assembler checks
Gaussian normal termination, validates every XYZ trajectory frame, and takes the
last frame only when its energy matches the final Gaussian archive. Failed
optimizations and product-backward initial guesses are excluded. It writes an
auditable mapped-reaction/TS CSV, route source index, and manifest under the
requested output directory; an incompatible record aborts publication.

The model job plugin ID is `tricycle.rits`; the SSH lifecycle plugin ID is `tricycle.rits.ssh`:

| Capability | Purpose |
| --- | --- |
| `rits.train` | Plan RitS training |
| `rits.finetune` | Fine-tune/continue training from a checkpoint |
| `rits.infer` | Plan native RitS TS candidate inference |
| `rits.bohr-submit` | Reuse the shared Bohr model job submission boundary |
| `rits.ssh.finetune` | Upload a bundle and launch fine-tuning in a remote Docker GPU container |
| `rits.ssh.status` / `rits.ssh.logs` | Query container job state and training logs |
| `rits.ssh.terminate` / `rits.ssh.download` | Stop a job or download explicitly selected training artifacts |

Training, fine-tuning, and inference all inherit [`tricycle-bohr`](../tricycle-bohr/README.md)'s `BohrModelJobRequest`, requiring explicit code artifacts, input directories, and actual launch commands.

## Model assets and versions

Default model assets are configured in [`src/tricycle_rits/assets/rits-model.toml`](src/tricycle_rits/assets/rits-model.toml). This file owns `model.repository`, `model.revision`, `model.checkpoint_sha256`, and checkpoint paths. Skills read those fields and describe procedures without copying concrete commits/hashes or changing whenever binding values change. `load_model_asset()` reads only local TOML; `require_checkpoint()` verifies checkpoint existence and SHA-256. Asset loading never downloads source or weights.

The repository named by `model.repository` is the authority for source versions.
Before a new live task, resolve the requested branch/tag against that GitHub
repository and pin the full commit in configuration and the run manifest. A local
path, its `origin` URL, or its HEAD alone does not prove that it matches the
requested remote version. Verify the delivered source against the selected commit;
record any local patch separately with its diff and hash. Existing tasks retain
their pinned revision. Offline planning must remain network-free.

Asset configuration uses `schema = "tricycle.rits-model/v1"` and a `[model]` table, the only two allowed top-level fields. The table accepts only fields declared by `RitsModelAsset`. `revision_kind` must be `git-commit`; optional `checkpoint_dataset` records the weights' source dataset.

`RitsPlugin.plan_job()` binds this provenance into each plan:

- `source_repository` and `source_revision`.
- The current mode's upstream entry point.
- `upstream_protocol` for training, `sample_transition_state` inference, or fine-tuning.

Requests with conflicting sources or entry points fail planning, preventing incomparable jobs under the same capability ID.

## Command construction

`tricycle_rits.commands` deterministically builds argv without executing commands:

| Builder | Entry point/purpose |
| --- | --- |
| `build_training_command` | Training through `scripts/train.py` |
| `build_finetune_command` | Fine-tuning from a checkpoint through `finetune_from` |
| `build_resume_command` | Resuming training through `resume` |
| `build_inference_command` | Native inference through `scripts/sample_transition_state.py` |
| `build_ts_pipeline_command` | The configured fork's `scripts/run_ts_pipeline.py` pipeline |

Native inference accepts exactly one of four input forms: a SMILES pair, an XYZ pair, `reaction_smarts`, or `reaction_file`. It generates RitS candidates; it does not perform the complete ReactionOpt profile postprocessing.

## Relationship to ReactionOpt profiles

Two execution layers must remain distinct:

1. Ordinary `rits.infer` uses the configured repository's pinned native inference entry point, `scripts/sample_transition_state.py`, to construct model inference jobs directly.
2. The complete TS branch in `reactionopt.profile` calls the RitS fork's `scripts/run_ts_pipeline.py`. This pipeline was added and is maintained in the fork; it is **not part of the official RitS release**. It may reuse official models/checkpoints and the candidate generator, while the fork pipeline implements stereo filtering, clustering, medoid prescreening, and staged g-xTB ranking.

ReactionOpt profile requests must therefore point `code_artifact`/`input_directory` at a fork checkout containing that script. Uploading the official RitS repository does not provide the pipeline entry point. The repository/revision in the default model TOML binds the configured fork's executable source. Weight origin and hashes are separate provenance; do not treat the original model release as this fork's code-version authority.

```mermaid
flowchart LR
    T["rits.train / finetune"] --> J["BohrModelJobRequest"]
    I["rits.infer"] --> R["sample_transition_state.py\nnative candidate inference"]
    P["reactionopt.profile"] --> F["RitS fork\nrun_ts_pipeline.py"]
    R --> J
    F --> J
    J --> B["BohrJobSpec"]
    B --> G["Injected BohrGateway"]
```

See [`tricycle-reactionopt/README.md`](../tricycle-reactionopt/README.md) for the three branches, explicit-hydrogen/atom-mapping requirements, internal TS pipeline filters, and final profile outputs. The RitS package neither receives nor matches ReactionOpt reactant/product endpoint conformers; all three profile branches are independent.

## Request examples

The repository provides:

- [`configs/example-rits-train-request.toml`](../../configs/example-rits-train-request.toml).
- [`configs/example-rits-infer-request.toml`](../../configs/example-rits-infer-request.toml).
- [`configs/example-rits-finetune-request.toml`](../../configs/example-rits-finetune-request.toml).

Plan only by default:

```bash
uv run --package tricycle-agent tricycle-agent plan \
  rits.infer configs/example-rits-infer-request.toml --run-id rits-infer-demo
```

Live execution requires explicit `--live`, valid input artifacts/checkpoints, and an injected Bohr adapter. Model jobs typically use `bash run.sh` in the upload directory to install current code and execute argv produced by the command builders. An image does not substitute for a source version.

## Internal-network Docker/SSH fine-tuning

All SSH lifecycle requests accept only fields declared by `RitsSshFinetuneRequest`; unknown fields fail planning.
The optional `container_cpuset_cpus` field passes a Docker CPU index/range selection
such as `0-15` through `--cpuset-cpus`; omitting it leaves the host CPU set unchanged.

`OpenSshRitsGateway` registers an SSH-backed Docker endpoint through `docker context create remote --docker host=ssh://...` and transfers files using OpenSSH/scp. `docker --context remote info/run/inspect/logs/stop` manages remote container lifecycle. Training uses `docker run --gpus ...` to execute the command in the requested image. The remote GPU host needs a Docker daemon and NVIDIA Container Toolkit, and the SSH user needs Docker socket access. The image must support the host NVIDIA driver and provide compatible PyTorch, CUDA, Python, and RitS dependencies.

SSH authentication uses the existing local agent/config; requests do not accept passwords or private-key contents. Configure known_hosts and SSH config for noninteractive authentication and strict host-key verification. An existing Docker context pointing to another endpoint is never overwritten.

Default planning reads no keys or SSH config, accesses neither the network nor remote Docker, and uploads no data. Only explicit `--live` injects and executes the OpenSSH/Docker context adapter. Containers remain detached for remote inspection; Docker logs provide training stdout/stderr. Containers always set `WANDB_MODE=disabled` and `WANDB_DISABLED=true`.

The training image in `docker/cu130/` starts from the remote host's existing Python 3.12/CUDA 12.8 runtime, upgrades PyTorch to official 2.12.0+cu130, and installs RitS runtime dependencies. Source code is not included in the image. Build it with:

```bash
docker --context remote build -t tricycle/rits-training:torch2.12.0-cu130 packages/tricycle-rits/docker/cu130
```

The fine-tuning bundle remains mounted at `/workspace/job`. Image setting `RITS_DEPS_IN_IMAGE=1` lets the mounted-source installer skip repeated dependency downloads while retaining GPU/version validation and editable installation for direct training-code updates.

```bash
uv run --package tricycle-agent tricycle-agent plan \
  rits.ssh.finetune configs/example-rits-ssh-finetune-request.toml \
  --run-id rits-internal-smoke

uv run --package tricycle-agent tricycle-agent run \
  rits.ssh.finetune configs/example-rits-ssh-finetune-request.toml \
  --run-id rits-internal-smoke --live
```

Use `rits.ssh.status`, `rits.ssh.logs`, `rits.ssh.terminate`, and `rits.ssh.download` for status, logs, stopping, and selected output downloads. Stopping is a destructive capability and requires `--confirm`. Downloads permit only explicitly configured remote relative paths, avoiding retrieval of the complete data bundle. See the [rits-ssh-finetune skill](../../.agents/skills/rits-ssh-finetune/SKILL.md) for CLI requests and safety boundaries.

SSH submission checks the complete bundle before contacting Docker/SSH. Installed
environments, cache directories, renamed venv markers, and environment members in
ZIP/tar inputs are rejected by the shared core transfer policy. Supply clean source,
dependency declarations, data, and required checkpoints; the selected container
environment remains authoritative. Downloads reject environment selectors, stage
selected outputs temporarily, and validate them before publication. Contamination
inside a selected remote directory is detected after transfer; temporary files are
discarded, existing local evidence is preserved, and the error identifies the path.

## Full-data generation fine-tuning

When explicitly requested, `full_training.py prepare --export <CSV> --source
<RitS> --output <new-directory>` uses the selected native DPA geometry parser
and the native inference `process_reaction_smarts` graph encoder with
`kekulize=true` and `add_stereo=true`. Training conditions therefore preserve
the same mapped SMILES E/Z and tetrahedral labels used at inference, including
unspecified stereochemistry. TS coordinates supply targets only; they must not
be used to reconstruct the conditioning graph or infer its stereo labels.
Native training's binary-adjacency stereo reconstruction is bypassed because
it loses bond orders and can produce conditions unavailable at inference.
Each exported geometry
produces exactly one training sample, without reverse augmentation. It validates
explicit hydrogens, complete atom maps, element order, finite coordinates, and
chemical bonds while preserving native inference stereo edges. The v3 manifest
records the worker, native geometry-preprocessor and inference-encoder hashes,
conditioning policy, and edge-label histogram. Previously prepared tensors and
trained checkpoints are not repaired in place: prepare into a new directory and
retrain only under the selected authorization. The DPA system charge from
the XYZ comment is repeated per atom; absent comments default to zero and must
agree with both mapped molecular net charges. This is not per-atom formal-charge
encoding. Source formal-charge/isotope counts are recorded. Every geometry is
retained; incompatible rows are recorded and abort preparation rather than
silently reducing the training corpus. Torch, PyG and RDKit come from the
selected Docker image, not the default planning environment.

The output contains all samples in `train_h.pt` and zero-length validation/test
datasets. Set `train.limit_val_batches=0`, disable evaluation callbacks, and
monitor `train/loss_epoch` for native checkpoint callbacks. Use the final
checkpoint for generation. These choices require explicit full-training
protocol authorization; do not apply them to heldout experiments.

The deterministic `functional-reactions.smi` selects up to 16 training reactions.
Native inference must also enable `--kekulize --add_stereo` and use the appropriate
system charge (zero for neutral inputs).
After native inference, `full_training.py verify-inference --reactions <SMI>
--xyz <XYZ> --report <JSON>` requires one finite, map-ordered structure per input.
This is a functional check, not an independent generalization or TS-validity
assessment. Stage this packaged module alongside the pinned native source; no
training implementation belongs in a task-specific launch script.

Run `tests/test_full_training_native.py` inside the selected RitS image with
`RITS_SOURCE` set to the pinned source directory. `RITS_WORKER` may select the
explicitly staged standalone worker. These integration tests cover E/Z and
tetrahedral labels, unspecified stereo, atom permutations, charge/isotopes,
coordinate-independent conditions and dataset serialization. They require no
model checkpoint or GPU; ordinary workspace tests skip them when the native
runtime is absent.
For exhaustive validation of a prepared corpus, also set
`RITS_PREPARED_DATASET` and `RITS_EXPORT`; optionally set
`RITS_VALIDATION_REPORT` to a new JSON path. The validator compares every saved
condition with native inference, verifies each TS target against the export and
checks all-data/empty-heldout counts without loading model weights.

## Validation

```bash
uv run pytest packages/tricycle-rits/tests
make check
```

See [`.agents/skills/rits-infer/SKILL.md`](../../.agents/skills/rits-infer/SKILL.md) for the inference skill's operational boundaries.

## Multi-route batch handoff

For acquisition, send a multi-reaction file to the configured source's native
`run_ts_pipeline.py` with disjoint index ranges; the hybrid queue shares GPU batches
across routes. Use `python -m tricycle_rits.batch_handoff` after each completed range
to select one minimum from its retained cluster representatives. The handoff checks
reaction identity, finite energy/coordinates, neutral charge, and mapped atom order.
It records routes without acceptable candidates and never substitutes an unranked
geometry. Its selected XYZ directory is the input for DPA TS preparation; inference
or input preparation does not establish optimization success.

## Explicit post-training handoff

`tools/rits_training_followup.py <request.json>` is an operations controller for
an explicitly authorized archive-and-diagnostic handoff. Without `--live` it only
prints the request. Live mode uses the existing SSH gateway to wait for successful
training and download selected outputs, requires final epoch/step and functional
inference receipts, verifies the checkpoint hash, and publishes a new archive.
The request binds all diagnostic command arguments, inputs and source hashes.
A per-request process lock prevents duplicate controllers; failures stop the
handoff without retrying ambiguous inference submissions or restarting queues.
State and logs remain in the owning task directory. Start only one controller;
inspect its state before any recovery. The local host must remain available for
SSH, download and subsequent diagnostic submission.

Geometry comparison is retrospective analysis in
`analysis/rits_geometry_comparison.py`, executed with the selected native RitS
runtime to preserve RDKit/stereo behavior. Its distance summaries are diagnostic,
not production acceptance criteria.
