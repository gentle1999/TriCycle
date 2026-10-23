# QM Campaign Supervision

## QM campaign startup and supervision

This application orchestration capability reuses domain plugins. Input is `configs/example-exploration-campaign.toml`; state is `campaign.toml` in a dedicated directory. On startup/handoff, read state, active task, and prior artifacts instead of relying on chat memory.

```bash
uv run --package tricycle-agent tricycle-agent campaign start campaign-request.toml
uv run --package tricycle-agent tricycle-agent campaign status --run-dir /absolute/campaign
uv run --package tricycle-agent tricycle-agent campaign tick --run-dir /absolute/campaign
uv run --package tricycle-agent tricycle-agent campaign watch --run-dir /absolute/campaign --live
```

`start` registers an already-submitted batch without contacting services. Default `tick/watch` is read-only dry-run: no credentials, agent invocation, or stage advancement. `--live` enables query/download/configured agent commands. Explicit user authorization for later batches permits `--live --allow-submit`, within `max_new_batches` and `max_selected_candidates`. These exclude the initial batch and are not monetary budgets.

`initial_selected_ids` should include the already-sampled set. Immutable `context_paths` files provide full structures, labels, and model information. Do not edit an active request to expand budget.

Only one process advances a campaign; exit releases its lock. `watch` polls and immediately continues after stage changes, without model calls just to wait. `--max-ticks N` bounds this supervision session; files retain state. Production restarts use existing supervisors/system services; TriCycle does not install them automatically.

## Delegated-agent protocol

When `agent_command = []`, the supervisor reads the task at `state.agent_task_path` and delegates it to one subagent. Assign each task to exactly one executor. The agent atomically writes the specified `response_path`. On handoff, check existing responses/selections first; do not regenerate completed decisions.

Alternatively inject `agent_command = ["/absolute/path/to/agent-wrapper", "argument"]`. The program appends absolute `task.toml` and `response.toml` paths and executes argv without a shell. The wrapper waits for completion, exits zero, and writes the response. Configure SDK/account access explicitly in the wrapper; the repository assumes no platform-specific subagent API. Logs/PID remain in the stage directory. Interrupted invocations are not blindly restarted.

### Analyzing stage

Read task batch/evidence/context and prior rounds. Follow [agent-authored-acquisition](../../agent-authored-acquisition/SKILL.md): verify all worker downloads, collect valid labels/failures, finish required model updates/inference and per-round RDKit analysis, inspect grouped errors, and generate a complete `exploration.round` TOML request. Independent model jobs must remain within existing authorization and preserve runs/artifacts. Planned checkpoints are not trained models. Do not submit new QM candidates.

`exploration_id`/`round_index` must match the task and `budget` cannot exceed remaining candidate allowance. `metadata.agent_acquisition.evidence` calculation_status/downloaded_results must exactly match `evidence.toml`. Use complete pools/history from context/prior rounds, not only top-N.

```toml
task_sha256 = "<SHA-256 of task.toml>"
request_path = "/absolute/persistent/exploration-round-request.toml"
request_sha256 = "<SHA-256 of request file>"
```

If candidates are exhausted or evidence supports a reached accuracy target, return `action = "stop"`, nonempty `reason`, and `task_sha256`. Preserve analysis and original supporting reports in the stage directory, not only chat text.

### Preparing stage

Validate task `selection_path`/`selection_sha256`. Use existing preparation capabilities to convert **all selected candidates** into a new independent QM batch, preserving mappings to actual calculation inputs. Do not submit. Create only nonempty workers; the current acquisition evidence contract rejects SKIPPED_EMPTY.

```toml
task_sha256 = "<SHA-256 of task.toml>"
batch_run_dir = "/absolute/path/to/new-prepared-batch"
plan_sha256 = "<SHA-256 of submit-plan.tsv>"
selection_sha256 = "<selection_sha256 from task>"
candidate_ids = ["<selected candidate ID>"]
```

The scheduler checks IDs, selection hash, and prepared files, then freezes worker-input hashes before submission. The preparer owns chemical mapping into Gaussian/DPA tasks; declaring IDs does not replace that validation.
