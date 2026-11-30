---
name: reaction-db-batch-import
description: "Plan one new reaction-database project from exactly one Bohr calculation batch."
---

# Import One Reaction Database Batch

Each request permits one new database project and exactly one prepared calculation batch. The adapter first creates the project, then imports recursively discovered `*.log` files under `logs_dir`. For substrate Gaussian and ORCA results, set `batch.file_suffixes = [".log", ".orcaout"]`. A mixed historical batch must preserve platform and source run paths in its staged relative paths and retain a selection manifest. Successful results must contain the database-generated `project_id`; a local slug is not a project ID. Do not append a second batch to the same request.

For a substrate result project, stage only Gaussian Opt+Freq outputs accepted by the campaign's full, strictly positive frequency gate. Stage an ORCA single point only when its corresponding Gaussian output is accepted and the ORCA status is accepted. Keep imaginary-frequency, incomplete, and rejected attempts in the source run records and an exclusion audit, outside the accepted-result database project. Reconcile the staged identities against the frozen substrate space before live import.

Record `provenance.workflow` and `provenance.initial_guess_source`; Bohr batches also require `bohr_job_group_id` and `bohr_project_id`. The default directory is `downloads/`. Selection is limited to logs: `.gjf`, `.json`, `.xyz`, and worker `.out` files are not uploaded.

Review output count, total bytes, batch fingerprint, selected suffixes, and project metadata in the dry-run plan:

```bash
uv run --package tricycle-agent tricycle-agent plan reaction-db.batch-import request.toml
```

Live import requires explicit injection of `ReactionDatabaseAdapter`. The supplied `McpReactionDatabaseAdapter` uses the database Streamable HTTP MCP API; the default CLI constructs/injects it from environment variables only during `--live` execution. Default paths read no database credentials, access no network, and create no project. Two batches require two requests and two internal project IDs.

Live configuration requires `TRICYCLE_REACTION_DB_MCP_URL`, `TRICYCLE_REACTION_DB_MCP_TOKEN`, `TRICYCLE_REACTION_DB_ORGANIZATION_ID`, and a separate `TRICYCLE_REACTION_DB_REST_TOKEN` for multipart uploads. The adapter calls MCP `create_project`, then groups uploads according to service limits and sends output bytes through multipart `POST /api/upload-batches` and `POST /api/upload-batches/{batch_id}/files`. These interfaces receive files and queue descriptions; the database handles RustFS staging and parsing through the same durable worker as single-file ingestion. Even colocated deployments must not substitute shared directories/path manifests.

`staged`, `queued`, and `processing` mean files entered the durable database queue; receipt status is `submitted`. Import submits the complete queue without waiting for MolOP parsing. Do not claim unavailable `ingestion_status` or cleaned-reaction counts as results. Preserve each batch/item ID, queue state, and failure sample in receipts. TLS verification is on by default.

Implementation: `packages/tricycle-reaction-db/src/tricycle_reaction_db/models.py`, `plugin.py`, and `mcp_adapter.py`.
