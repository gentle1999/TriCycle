---
name: reaction-db-export-rxnresid
description: "Export native reaction thermodynamics and adapt ene/diene identities across mapping conventions, or export the GT RxnResid contract."
---

# Export RxnResid Mapped-Reaction Data

## Native thermodynamics export and substrate adaptation

For candidate/evaluation pool updates with ene/diene identities, prefer database `export_mapped_reaction_thermodynamics_csv`, without reconstructing labels locally or expanding rows from TS input provenance:

```bash
uv run --package tricycle-agent python -m tricycle_reaction_db.pools export \
  --config configs/database-sampling-pools.toml --live
```

Without `--live`, only an offline plan is generated, with no credentials or database access. Injected `ReactionThermodynamicsCsvAdapter.export_thermodynamics_csv(ReactionFilterRequest, destination)` downloads CSV, passes fixed reaction SMARTS as database `rxn_smarts` filter_expression, paginates by offset, validates project/count/cursor/field consistency, and preserves complete native CSV plus receipt.

Sampling dataset configuration requires `[export_filters] has_activation_gibbs_free_energy = true`. Pass this native database parameter on every page and retain it in `receipt.arguments`. Do not export unlabeled rows and delete them locally. Fail immediately if returned rows violate the filter. Optional `has_reaction_gibbs_free_energy` may also be supplied; activation-energy targeting does not require non-null reaction energy.

Reuse a native export offline with `adapt --config <config> --root <export-directory> --output-root <new-directory>`. This validates project-scoped receipt and original SHA-256 without querying the database.

Native CSV has one row per thermochemistry profile. Preserve all theory levels, temperatures, energies, and stage timings; do not select `profiles[0]`, minimum activation, or combine profiles. This differs from the dedicated six-column GT contract below and must not silently replace historical experiment labels.

Read the [dataset adaptation contract](../../../docs/reaction-dataset-adaptation.md) before execution. Reuse `mapping-independent-stereo-graph-v2`, not ad hoc reconstruction scripts. Parse stereochemistry with explicit hydrogens before ignoring map numbers; establish identity through bidirectional stereochemical matching of full molecular graphs. Connectivity strings only retrieve candidates, never prove pairing. Preserve E/Z, chirality, isotopes, charges, and radicals.

Revalidate old canonical-string aliases against the same project's original mapped-reactant/artifact bindings. Proxy pools cannot use GT aliases/labels; TS input IDs must not expand native rows. Add ene_id, diene_id, pair_id, and match status to every row while preserving original fields/count. Keep ambiguous/unmatched rows in the main table and also `unmatched.csv`; never guess or delete labels because matching failed. Write GT to evaluation and proxy pools to candidates.

Current native timing columns use `*_cpu_time_hours`, including database pair summaries in `substrate_pair_*_cpu_time_hours`. CPU hours are already core-hours; never divide them by 3600 or multiply by allocated cores. Preserve values and nulls. Historical `*_running_time_seconds` columns retain seconds with unspecified CPU/elapsed basis; receipts must describe the actual column units.

Export/adapt generates `native-pair-cpu-times.csv` when the native CPU schema is present. It validates identical repeated pair summaries and unique pair/key correspondence, then retains one summary per pair without summing reaction/profile rows. Retain `substrate_pair_total_cpu_time_hours` as the native reaction-space cost view. Matched experiments must instead explicitly bind the all-input `requested-pair-costs.csv` ledger with `cost_column = "requested_total_core_hours"`; the two scopes must not be added together. Keep the database pair reaction count separate from the labeled exported count. Missing costs must fail sampling preparation; do not substitute zero, wall time, GT cost, or a stage-only cost. Native ledgers cover exported pairs, so costs for unlabeled attempts require additional explicitly bound evidence. Cross-pair shared-file deduplication is not implied.

For all requested attempts, use the project-wide artifact catalog and `requested-pair-costs.csv`, grouped by `Input ene` / `Input diene` file notes. Do not restrict the artifact query by energy availability, reaction membership, or successful ingestion. Deduplicate artifact IDs, preserve unlabeled input pairs, and report unassigned notes separately. Repeated profile rows carry the same pair total and must not multiply charges.

When CPU correction from original logs is requested, run `python -m tricycle_reaction_db.pools cpu-costs --config <config> --source-root <original-log-root> --live`. The default is an offline plan; reusable output is under `artifacts/datasets/`. Explicit `--output-root` and `--resume` preserve an existing task. The reader verifies bytes against database size/SHA-256, extracts only Gaussian `Job cpu time`, and keeps per-file evidence and receipts. Include failed/error-terminated jobs and retries. Never add elapsed time, multiply CPU seconds by cores, or infer CPU time from mixed database durations. Sum all known CPU contributions for each pair even when source bytes or CPU footers are missing, including available CPU footers from incomplete files. Export the sum in the total CPU/core-hour fields and retain missing counts and coverage status separately. When no contribution is known, report a zero known sum with missing status, not a verified zero cost. Request the complete artifact byte size through MCP, without a hardcoded client cap; preserve download failures and never use truncated previews. ORCA outputs without explicit aggregate CPU accounting remain missing; do not turn their runtime or requested core count into actual CPU time. Resume retries incomplete records and archives the previous per-file evidence. Database updates and historical snapshot switches remain separate actions.

Receipts retain strategy/RDKit versions, source-row hashes, and matching evidence. Report input-pair coverage, database export completeness, and adaptation coverage separately. Investigate mapping/matched-pair changes through structural equivalence before claiming missing data. Changed adaptation policy uses a new output directory and new coverage assessment.

## Frozen sampling space

The active pin is referenced by `configs/frozen-sampling-space.toml`. Before subsequent experiments run `python -m tricycle_sampling.active_learning verify-frozen-db --config configs/frozen-sampling-space.toml` offline. Do not choose data via latest directories or new database queries; retain earlier experiments' snapshots.

New RxnResid experiments set `[dataset] frozen_space_config = "configs/frozen-sampling-space.toml"`. The loader binds four collections; validate/prepare rechecks hashes and records the space version.

When the user requests a new frozen space, use `python -m tricycle_sampling.active_learning freeze-db --root <native-export-directory> --snapshot-id <version-id> --pin-config <new-config-path>`. Never overwrite old pins/output directories. The native receipt must prove `has_activation_gibbs_free_energy=true`. Validate complete GT substrate Cartesian product, finite labels, and original-field preservation without local row selection/deletion.

For matched experiments, add `--input-cost-root <all-input-cpu-export-directory>`.
The freezer validates project identity, catalog/evidence/ledger hashes, full registry
coverage and CPU units; it pins these ledgers as primary `resources`, retains native
CPU summaries separately, and archives the independent evidence. Partial CPU sums
may be preserved in a snapshot with missing counts, but still block strict experiment
preparation. Keep `cost_column = "requested_total_core_hours"` explicit in the
experiment configuration and let its frozen pin resolve collection/resource paths.

Preserve the complete labeled native export and adaptation evidence under `audit/source-export`, including adaptation records and the structure registry. Current package code provides execution; fixed manifest SHA-256 and per-file hashes lock data version. Freezing does not query the database, choose minimum/mean profiles, or reconstruct labels. Create a new version pin for dataset changes and update the active reference only with user authorization, preserving old pins/snapshots.

Sampling registries contain only IDs/SMILES; source registries containing historical QM fields stay in evaluation/provenance. GT labels/evaluation results remain excluded from acquisition decisions. New CPU-schema snapshots pin the native pair ledger and its receipt with the collections. Experiment resources must also cover attempted unlabeled pairs; missing costs block preparation. Preserve historical pins and records.

## Dedicated GT RxnResid contract

This interface accepts only its implementation-designated GT project. Read `project_id` from the [request configuration](../../../configs/example-reaction-db-rxnresid-export.toml); other projects use native CSV export above. The GT ID is not a global default. Require `cleaned_only = true` and database actual-reaction `reaction_smarts`, never `reaction_class`:

```text
[#6,#7]=,:[#6,#7].[#6,#7]=,:[#6,#7]-,:[#6,#7]=,:[#6,#7]>>[#6,#7]1[#6,#7][#6,#7][#6,#7]=,:[#6,#7][#6,#7]1
```

## Database MCP queries

Execute `reaction-db.export-rxnresid` through injected `McpReactionDatabaseAdapter`, using MCP `compose_query`, not REST CSV routes:

1. Call `MappedReactionQueryService.list_mapped_reactions` with `project_id` and full `reaction_smarts`; consume all `items` using returned `page` metadata.
2. For each summary `id`, call `ReactionEnergyQueryService.get_mapped_reaction_thermodynamics` with the same project.
3. Use returned mapped SMILES and materialized profile. Energies and stage times must come from the same profile; do not recalculate, splice, or guess from logs.

Use the adapter's project-scoped query construction, not arbitrary GraphQL assembled in the skill. Every call uses the same `project_id`. Mapping queries take `reaction_smarts`, not `reaction_class`, extra `filter_expression`, or REST `has_*` parameters. Current `compose_query` complexity limit is 250; the current projection allows at most 24 thermodynamics queries per GraphQL alias batch. Split larger batches.

Project-scoped mapped reactions and materialized thermodynamics are authoritative cleaned data. Missing materialization never permits local-log fallback.

## Fields, units, and provenance

The six required CSV columns map as follows:

| MCP field | CSV column |
| --- | --- |
| `mapped_reaction_smiles` | `mapped_reaction_smiles` |
| `reaction.gibbs_free_energy_kcal_mol` | `reaction_free_energy` |
| `activation.gibbs_free_energy_kcal_mol` | `activation_free_energy` |
| `reactants_running_time_seconds` | `reactant_compute_seconds` |
| `transition_state_running_time_seconds` | `transition_state_compute_seconds` |
| `products_running_time_seconds` | `product_compute_seconds` |

Energy units are `kcal/mol`; timings are seconds. Leave null timings blank, never estimated. The current MCP adapter selects the first materialized profile, `profiles[0]`; all values in a row come from that profile, without mixing theory/temperature/profile fields. Missing or empty materialized profiles, or an invalid profile format, fail the export; do not query local files. Within a valid materialized profile, a missing reaction/activation object or required free energy excludes the row with a recorded reason and count. Required CSV columns remain present; never fabricate values.

Successful receipts declare `RXNRESID_EXPORT_API_CONTRACT` and retain `compose_query` provenance: MCP app name, service/method, `project_id`, unchanged `reaction_smarts`, mapping-page count, exported rows, `energy_unit = "kcal/mol"`, `timing_unit = "seconds"`, `cleaned_only = true`, and incomplete-thermochemistry exclusions. Never include bearer tokens. Failed MCP queries, returned errors, mismatched project IDs, or missing receipt evidence preclude success.

Read `TRICYCLE_REACTION_DB_MCP_URL`, `TRICYCLE_REACTION_DB_MCP_TOKEN`, and optional `TRICYCLE_REACTION_DB_MCP_APP_NAME` at runtime from the environment, never TOML credentials. Example request: `configs/example-reaction-db-rxnresid-export.toml`.

```bash
uv run --package tricycle-agent tricycle-agent run \
  reaction-db.export-rxnresid \
  configs/example-reaction-db-rxnresid-export.toml \
  --run-id rxnresid-ground-truth-export --live
```

Store CSV, receipts, and run records in `runs/YYYY-MM-DD/<local-timestamp>/record/`, replacing `runs/` with `TRICYCLE_RUN_ROOT` when set.

This record is the evidence for an individual export operation. Bulk reusable sampling-pool bundles produced by `tricycle_reaction_db.pools` instead default to `artifacts/datasets/`; downstream experiments reference their manifests. Keep independent comparisons and figures in `reports/`. Apply [run record scope](../../../docs/run-records.md) and preserve existing explicit export/recovery paths.
