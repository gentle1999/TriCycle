# tricycle-reaction-db

`tricycle-reaction-db` is the boundary for importing reaction calculation logs into a database and exporting training data. It handles request validation, batch file boundaries, database-authoritative filters, export field contracts, and provenance receipts. Injected adapters implement the actual database API, credentials, and schema.

Native sampling-pool export and adaptation live in `pools.py`; `substrate_adaptation.py` contains the sole implementation of substrate stereochemical identity matching. Install `tricycle-reaction-db[adaptation]` for RDKit; ordinary database interfaces require no chemistry dependencies. Use the package CLI directly:

Reusable pool exports default to `artifacts/datasets/<date>/<timestamp>/database-sampling-pools/`. Their manifest retains export/adaptation provenance alongside the data; downstream runs reference the bundle. Explicit output roots remain supported. Individual task execution records still follow [run record scope](../../docs/run-records.md).

```bash
uv run --package tricycle-reaction-db --extra adaptation python -m tricycle_reaction_db.pools export --config configs/database-sampling-pools.toml
uv run --package tricycle-reaction-db --extra adaptation python -m tricycle_reaction_db.pools adapt --config configs/database-sampling-pools.toml --root /absolute/export --output-root /absolute/new-adaptation
```

`export` defaults to an offline plan and reads the database through an adapter only with explicit `--live`. `adapt` verifies the native export receipt and preserves every source field and row. Neither operation depends on sampling, analysis, or tools.

### Requested computation costs

Current native thermodynamics exports use `reactants_cpu_time_hours`,
`transition_state_cpu_time_hours`, `products_cpu_time_hours`, and
`total_cpu_time_hours`, plus `substrate_pair_key`, `substrate_pair_reaction_count`,
and the four corresponding `substrate_pair_*_cpu_time_hours` fields. These are
CPU hours, already equivalent to core-hours; never divide by 3600 or multiply
by allocated cores. Receipts describe units per column; historical
`*_running_time_seconds` fields retain seconds with unspecified CPU/elapsed basis.

`native_costs.py` validates repeated database pair summaries and emits
`native-pair-cpu-times.csv` and its hash-bound receipt. It retains one summary
per native pair key without summing reaction/profile rows or modifying labels.
`substrate_pair_total_cpu_time_hours` is the native reaction-space cost column. Matched experiments explicitly use `requested_total_core_hours` from the additional all-input `requested-pair-costs.csv` ledger to include unsuccessful and unlabeled attempts; do not add the two views. Conflicting
summaries or pair/key identities fail validation; missing values remain blank.
The native pair reaction count can exceed the labeled exported reaction count.
This ledger covers exported pairs and does not prove deduplication of files
shared across different pairs or projects.

Pool exports also snapshot `ArtifactQueryService.list_artifacts` for the entire project, without reaction, energy, or success filters. `artifact_costs.py` groups calculation outputs using the exact `Input ene: id=...` and `Input diene: id=...` file notes and deduplicates by artifact file ID. `requested-pair-costs.csv` retains pairs without successful labels. Matched reaction rows receive the same pair total; repeated profiles must not be charged repeatedly. Input notes never reassign reaction structures or labels. Unassigned/shared files remain in `unassigned-cost-files.jsonl` rather than being allocated arbitrarily.

The requested-input ledger is separate provenance. Its `requested_*` CPU fields
require independent log-derived evidence. Matched experiments explicitly bind
this all-input ledger for actual sampling costs; it is not an automatic fallback
for native pair totals and the two views must not be added. A zero known sum with missing evidence is not a free attempt.

Database `running_time_seconds` is retained as original evidence, not assumed to be CPU time. To obtain CPU-only totals from original Gaussian logs before database timing corrections, use:

```bash
uv run --package tricycle-agent python -m tricycle_reaction_db.pools cpu-costs \
  --config configs/database-sampling-pools.toml \
  --source-root /absolute/path/to/original-logs --live
```

`cpu_times.py` verifies source size and SHA-256 against the project catalog, extracts `Job cpu time` including error terminations, and excludes `Elapsed time`. Each job requires a CPU footer and termination record; truncated jobs retain a known-time lower bound. Local roots are explicit, searched by filename/size with hash verification; missing local bytes use the database download adapter. MCP downloads request the complete catalogued file size, without a client-side size cap; separately configured REST credentials are optional. Server access or size errors remain explicit unavailable-source evidence. Previews never substitute for complete files. ORCA outputs without explicit aggregate CPU accounting remain `cpu-time-not-reported`; runtime multiplied by requested cores is not substituted for actual CPU use. No database values or reaction energies are rewritten.

The standalone output defaults to `artifacts/datasets/<date>/<timestamp>/requested-cpu-costs/`. `--output-root` preserves an explicit destination, and `--resume` verifies the existing request, reuses complete per-file evidence, and retries incomplete/unavailable records while preserving the previous attempt journal. `--workers` controls bounded file reading (default 4, maximum 8). Without `--live`, planning reads no credentials or source logs.

`requested_total_cpu_time_seconds` sums all known, verified CPU contributions, including available footers from incomplete files; `requested_total_core_hours` divides that sum by 3600 without a core multiplier. Missing CPU contributions do not suppress either total. `requested_known_cpu_time_seconds` retains the same sum, while `requested_missing_cpu_time_count` and `requested_cost_status` describe coverage independently. When all CPU contributions are missing, the sum is zero and the status remains missing; this is not a claim of zero consumption. The aggregation policy is `sum-known-cpu-times-v1`. Original database running-time totals are separate fields. Completeness covers catalogued files with unique pair notes; absent files and unassigned shared resources remain explicit coverage limits. `artifact-cpu-times.jsonl` and its receipt preserve file IDs, hashes, extraction policy, timing lines, and availability. Offline adaptation consumes these receipts when present; exports adapted without them have zero known CPU sums and explicit missing-CPU counts/status.

Requests accept only model-declared fields. Batch import uses `slug` / `name` in `[project]` and `batch_id` / `root` in exactly one `[batch]`; single-record validation uses `[record]`. Export directories use `destination`. Legacy aliases, flat project fields, and `batches` input are rejected.

## Capabilities

The native plugin ID is `tricycle.reaction-database`:

| Capability | Purpose |
| --- | --- |
| `reaction.validate` | Validate one reaction record |
| `reaction.ingest` | Ingest one reaction record through a repository/adapter |
| `reaction.upsert` | Expose the repository write boundary |
| `reaction.batch.validate` | Parse and audit one calculation-log batch |
| `reaction.batch.ingest` | Import one batch into one new project |
| `reaction.filter.cycloaddition` | Filter cleaned data using the fixed cycloaddition rxn-SMARTS |
| `reaction.space.rits.export` | Export mapped reactions and TS structures for RitS |
| `reaction.space.rxnresid.export` | Export energies and stage-specific timings for RxnResid |

Common application operation names are `reaction-db.ingest`, `reaction-db.batch-import`, `reaction-db.filter`, `reaction-db.export-rits`, and `reaction-db.export-rxnresid`.

## Batch import boundary

`ReactionBatchImportRequest` enforces one new internal database project and one batch per request:

- Describe the project with a lowercase slug and name; an existing `project_id` is not allowed.
- The batch root must exist. By default, select only `*.log` recursively under `downloads/`. Set `batch.file_suffixes = [".log", ".orcaout"]` for Gaussian and ORCA substrate batches. Scheduler `*.out` files are excluded.
- Reject symlinks, escaping paths, nonregular files, and empty batches.
- Record log count, total bytes, and manifest digest in the plan.
- Preserve Bohr job group ID, Bohr project ID, workflow, and initial-guess provenance for Bohr sources. For a mixed historical substrate batch, keep each source platform and run path in the staged relative path and record the selection manifest in batch metadata.
- If no explicit idempotency key is supplied, derive one deterministically from the project, batch, and manifest digest.

This prevents accidental upload of Gaussian inputs, worker outputs, or sibling-directory files during batch import.

## Database-authoritative filtering

Filtering uses the database's actual `reaction_smarts` predicate:

```text
[#6,#7]=,:[#6,#7].[#6,#7]=,:[#6,#7]-,:[#6,#7]=,:[#6,#7]>>[#6,#7]1[#6,#7][#6,#7][#6,#7]=,:[#6,#7][#6,#7]1
```

Requests must specify `reaction_filter="cycloaddition"`, `cleaned_only=true`, and the complete `reaction_smarts` above. `reaction_class` is unsupported. TriCycle neither reinterprets reaction classes locally nor infers mapped reaction relationships from logs.

## Standard exports

### RitS

The minimum `RitsDatasetExportRequest` field contract includes:

- `mapped_reaction_smiles`.
- The corresponding `ts_structure`, materialized as XYZ by default.
- Database project ID, fixed reaction SMARTS, exported row count, and provenance.

Through `compose_query`, the MCP adapter calls the database's `MappedReactionQueryService.list_mapped_reactions` with the fixed reaction-SMARTS filter. It then calls `export_mapped_reaction_transition_state_geometries` in bounded pages using the `after_binding_id` cursor. This tool returns mapped-SMILES keys, verified geometries, and per-atom map numbers. The adapter requests `include_calculations=false` to omit unrelated scientific arrays without omitting geometry bindings, and supports geometry schemas v1 through v3. The adapter sorts coordinates by map number and materializes XYZ files page by page. A successful receipt records `RITS_EXPORT_API_CONTRACT`, filtering and geometry MCP tool provenance, page count, and exported row count.

### RxnResid

`RxnResidDatasetExportRequest` exports through the database MCP `compose_query` interface:

- `mapped_reaction_smiles`.
- `reaction_free_energy` and `activation_free_energy`.
- `reactant_compute_seconds`, `transition_state_compute_seconds`, and `product_compute_seconds`.

The adapter first pages mapped reactions by internal `project_id` and the actual `reaction_smarts`, then reads materialized thermodynamics profiles using batches of at most 24 aliased queries. Each row's energies and stage timings come from the same `profiles[0]`; they are neither recomputed nor assembled from local logs. Missing or malformed profiles fail the export. Records missing reaction or activation energies are excluded with counted reasons; null stage timings remain empty. Receipts record MCP query provenance, project ID, filter, pages, batches, row counts, and units, without bearer tokens.

The [export request model](src/tricycle_reaction_db/models.py) supplies the default project; actual tasks should bind their intended project explicitly. Without an explicit `destination`, the CSV and `receipt.json` are written to `$TRICYCLE_RUN_ROOT/YYYY-MM-DD/<local-timestamp>/record/`; `TRICYCLE_RUN_ROOT` defaults to `runs/`.

## Architecture and adapter boundary

```mermaid
flowchart LR
    Q["TOML request"] --> V["Typed request +\nfixed predicate validation"]
    V --> P["TaskPlan\nor local batch manifest"]
    P --> A{"Operation"}
    A -->|ingest| I["ReactionDatabaseAdapter"]
    A -->|filter| F["database-authoritative filter"]
    A -->|RitS export| R["mapped reactions + XYZ resources"]
    A -->|RxnResid export| X["thermodynamics MCP queries"]
    I --> O["receipt + provenance"]
    F --> O
    R --> O
    X --> O
```

`ReactionDatabaseAdapter` provides live import, filtering, and both export methods. The bundled `McpReactionDatabaseAdapter` calls `create_project` and `compose_query` through the database's Streamable HTTP MCP endpoint. RxnResid export uses paginated mapped-reaction and materialized thermodynamics MCP queries. Import creates a durable queue with `POST /api/upload-batches`, then uploads log bytes through multipart `POST /api/upload-batches/{batch_id}/files`. This batch API shares RustFS staging and background workers with single-file `upload_calculation_log` and requires no database-visible shared directory.

The import receipt means files have entered the durable queue (`submitted`). It retains every queue ID and status but does not wait for asynchronous MolOP parsing or fill in cleaned-reaction counts. `ReactionRepository` supplies the single-record write boundary. Dry-run only parses requests, discovers files, and creates plans/receipt shapes; it writes no database records, sends no MCP requests, and creates no remote projects. Tests can use `InMemoryReactionRepository` or an in-memory adapter.

MCP endpoint/token, REST bearer token, organization ID, and timeout policy are read only from live environment variables and must never be saved in request TOML. `TRICYCLE_REACTION_DB_REST_TOKEN` must be an OIDC/REST bearer token accepted by the database. MCP access tokens are only for `/mcp/` and are never reused as a REST fallback.

To verify connectivity, call `McpReactionDatabaseAdapter.list_projects()`. This read-only MCP `list_projects` operation creates no projects and submits no files.

## CLI examples

See [`configs/example-reaction-db-batch-import.toml`](../../configs/example-reaction-db-batch-import.toml) for batch import. Filtering/export examples:

- [`configs/example-reaction-db-filter.toml`](../../configs/example-reaction-db-filter.toml).
- [`configs/example-reaction-db-rits-export.toml`](../../configs/example-reaction-db-rits-export.toml).
- [`configs/example-reaction-db-rxnresid-export.toml`](../../configs/example-reaction-db-rxnresid-export.toml).

Plan a RitS export:

```bash
uv run --package tricycle-agent tricycle-agent plan \
  reaction-db.export-rits \
  configs/example-reaction-db-rits-export.toml --run-id db-rits-export-demo
```

Live import/export requires an application-injected adapter and explicit live execution. Request files must not contain database credentials.

## Results and validation

A successful receipt records at least project ID, filter, row count, destination files, API contract, and actual request shape. RxnResid validates mapped-reaction and thermodynamics `compose_query` provenance; RitS validates database filtering and paginated geometry MCP tool provenance. Incorrect endpoints, `reaction_class`, missing request evidence, and missing units are rejected.

```bash
uv run pytest packages/tricycle-reaction-db/tests tests/test_framework.py
make check
```

See [`docs/reaction-db.md`](../../docs/reaction-db.md) for the full object hierarchy, query boundaries, and skill entry points.
