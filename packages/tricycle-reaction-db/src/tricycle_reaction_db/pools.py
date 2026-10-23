"""Export or adapt database pools through an explicit database adapter."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tomllib
from pathlib import Path

from tricycle_core import timestamped_run_directory
from tricycle_core.io import file_sha256 as _sha256
from tricycle_core.io import write_delimited as _write_csv

from tricycle_reaction_db import ReactionThermodynamicsCsvAdapter

from .artifact_costs import append_requested_costs
from .cpu_times import ArtifactCostAdapter
from .native_costs import write_native_pair_cpu_times
from .substrate_adaptation import adapt_database_export


def _resolve_path(value: object, *, base: Path) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(expanded)
    return (path if path.is_absolute() else base / path).resolve()

def _optional_path(value: object, *, base: Path) -> Path | None:
    if value is None or not str(value).strip():
        return None
    return _resolve_path(value, base=base)


def _supplement_costs(folder: Path, adapted: dict[str, object], project_id: str) -> None:
    costs = append_requested_costs(folder, project_id=project_id)
    adapted["requested_costs"] = costs
    adapted["sha256"] = costs["collection_sha256"]
    native_costs = write_native_pair_cpu_times(folder, project_id=project_id)
    if native_costs is not None:
        adapted["native_pair_cpu_times"] = native_costs
    (folder / "adaptation.json").write_text(
        json.dumps(adapted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

def export_database_collections(
    config_path: Path, *, live: bool = False, adapter: ReactionThermodynamicsCsvAdapter | None = None,
    output_root: Path | None = None,
) -> dict[str, object]:
    """Reuse the native database exporter and structure adaptation for all pools.

    Planning is offline. A database adapter is constructed only for explicit
    live execution; callers can inject one for testing or other runtimes.
    """
    from tricycle_reaction_db import ReactionFilterRequest


    config_path = config_path.resolve()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    registry = _resolve_path(config["substrate_registry"], base=config_path.parent)
    export_filters: dict[str, bool] = {}
    for name, value in config.get("export_filters", {}).items():
        if name not in {"has_activation_gibbs_free_energy", "has_reaction_gibbs_free_energy"} or type(value) is not bool:
            raise ValueError("native export filters must be supported boolean presence filters")
        export_filters[name] = value
    projects = config["projects"]
    if not isinstance(projects, list) or not projects:
        raise ValueError("export configuration needs [[projects]]")
    names = [project["name"] for project in projects]
    if len(set(names)) != len(names) or any(
        not name or Path(name).name != name or name in {".", ".."} for name in names
    ):
        raise ValueError("project names must be unique directory names")
    gt_id = "00000000-0000-7000-8000-000000000201"
    for project in projects:
        if project["role"] not in {"candidate", "evaluation"}:
            raise ValueError("project role must be candidate or evaluation")
        if (project["role"] == "evaluation") != (project["project_id"] == gt_id):
            raise ValueError("ground truth must be isolated as an evaluation project")
    requests = [ReactionFilterRequest(project_id=project["project_id"]) for project in projects]
    plan: dict[str, object] = {
        "config": str(config_path), "substrate_registry": str(registry),
        "tool_name": "export_mapped_reaction_thermodynamics_csv",
        "export_filters": export_filters,
        "profile_policy": "all database-exported profiles; no label selection",
        "requested_cost_policy": "all project calculation files grouped by input-pair notes, deduplicated by file ID",
        "requested_cost_timing_basis": "sum verified CPU contributions only; database seconds remain untrusted",
        "sampling_cost_column": "substrate_pair_total_cpu_time_hours",
        "sampling_cost_unit": "core_hours",
        "projects": projects, "dry_run": not live,
    }
    if not live:
        return plan
    if adapter is None:
        from tricycle_reaction_db import McpReactionDatabaseAdapter

        adapter = McpReactionDatabaseAdapter.from_env(Path.cwd() / ".env")
    root = output_root or timestamped_run_directory(Path("artifacts/datasets"), "database-sampling-pools")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, root / "request.toml")
    manifests = {}
    for project, request in zip(projects, requests, strict=True):
        folder = root / ("evaluation" if project["role"] == "evaluation" else "candidates") / project["name"]
        raw = folder / "database-export.csv"
        print(f"Exporting {project['name']} using the database CSV tool", flush=True)
        exported = adapter.export_thermodynamics_csv(request, raw, **export_filters)
        catalog = adapter.export_artifact_catalog(request, folder / "artifact-catalog.jsonl")
        aliases = _optional_path(project.get("source_aliases"), base=config_path.parent)
        adapted = adapt_database_export(
            raw, registry, folder, source_aliases=aliases, project_id=project["project_id"]
        )
        _supplement_costs(folder, adapted, project["project_id"])
        manifests[project["name"]] = {
            "export": dict(exported), "artifact_catalog": dict(catalog), "adaptation": adapted,
        }
        print(
            f"{project['name']}: {adapted['row_count']} rows; "
            f"matches {adapted['match_status_counts']}", flush=True,
        )
    result = {**plan, "root": str(root), "pools": manifests}
    (root / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (root / "README.md").write_text(
        "# Database-exported sampling pools\n\n"
        "`database-export.csv` is the paginated native database CSV. "
        "`reaction-collection.csv` appends ene/diene matching fields and is sorted by pair. "
        "Every native profile row and original field is preserved. "
        "`unmatched.csv` lists records without a unique pair; these remain in the main table.\n\n"
        "Ground truth lives under evaluation; proxy pools live under candidates. "
        "Matching uses structures only and optional project-specific, database-verified "
        "reactant aliases. No TS input-source reassignment or row expansion is applied.\n\n"
        "Different thermodynamics profiles are preserved separately. This export does not "
        "choose a training-label policy. Native *_cpu_time_hours fields are CPU hours. "
        "When present, native-pair-cpu-times.csv retains one identical database pair summary "
        "per substrate pair; substrate_pair_total_cpu_time_hours is used directly as core-hours "
        "without a seconds conversion or core multiplier. Never sum its repeated reaction rows. "
        "Missing native CPU values remain blank and cannot be treated as zero cost. "
        "Native pair totals cover exported pairs and do not establish cross-pair shared-file deduplication. "
        "Phase runtimes are exported values, not a complete "
        "sampling cost ledger. `requested-pair-costs.csv` groups every catalogued calculation "
        "file by its input-pair notes, including failures and retries, once per file ID. "
        "Pairs without successful labels remain in this ledger. Pair costs appended to "
        "profile rows repeat and must be charged once per project/pair. "
        "`unassigned-cost-files.jsonl` preserves files without unique pair notes; no shared "
        "substrate allocation is guessed. CPU totals sum all known verified CPU contributions "
        "even when some are missing; missing counts and coverage status remain explicit. "
        "With no verified CPU evidence the sum is zero and marked missing, not complete. "
        "Database seconds have unverified CPU/wall-clock semantics and never supply CPU totals. "
        "Missing fields remain blank. Receipts record source hashes and pagination; "
        "the database does not provide a cross-page transaction snapshot.\n",
        encoding="utf-8",
    )
    return result

def _main_export_database(args: argparse.Namespace) -> int:
    result = export_database_collections(
        args.config, live=args.live, output_root=args.output_root
    )
    print(json.dumps({key: value for key, value in result.items() if key != "pools"}, indent=2))
    return 0

def adapt_database_collections(
    config_path: Path, root: Path, *, output_root: Path | None = None,
) -> dict[str, object]:
    """Replay the existing adaptation offline against verified native exports."""

    config_path = config_path.resolve()
    root = root.resolve()
    source_root = root
    if output_root is not None:
        root = output_root.resolve()
        if root == source_root or source_root in root.parents:
            raise ValueError("adaptation output must be a new directory outside its source")
        shutil.copytree(source_root, root)
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["adapted_from"] = str(source_root)
    manifest["root"] = str(root)
    manifest["config"] = str(config_path)
    manifest["adaptation_config_sha256"] = _sha256(config_path)
    manifest["projects"] = config["projects"]
    if config_path != (root / "request.toml").resolve():
        shutil.copyfile(config_path, root / "request.toml")
    registry = _resolve_path(config["substrate_registry"], base=config_path.parent)
    for project in config["projects"]:
        folder = root / ("evaluation" if project["role"] == "evaluation" else "candidates") / project["name"]
        raw = folder / "database-export.csv"
        exported = json.loads(raw.with_suffix(".receipt.json").read_text(encoding="utf-8"))
        if exported["project_id"] != project["project_id"] or exported["sha256"] != _sha256(raw):
            raise ValueError("native export no longer matches its project-scoped receipt")
        aliases = _optional_path(project.get("source_aliases"), base=config_path.parent)
        adapted = adapt_database_export(
            raw, registry, folder, source_aliases=aliases, project_id=project["project_id"]
        )
        pool = {"export": exported, "adaptation": adapted}
        if (folder / "artifact-catalog.jsonl").exists():
            _supplement_costs(folder, adapted, project["project_id"])
            pool["artifact_catalog"] = json.loads(
                (folder / "artifact-catalog.receipt.json").read_text(encoding="utf-8")
            )
        manifest["pools"][project["name"]] = pool
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = [
        "# Export and substrate matching statistics", "",
        "Each database export row remains independent; only ene/diene matching fields are appended. Original fields and row counts have been verified row by row.", "",
        "| Pool | Native export rows | Matched rows | Unmatched rows | With activation free energy | Matched labeled rows | Labeled pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    statistics: list[dict[str, object]] = []
    for name, pool in manifest["pools"].items():
        counts = pool["adaptation"]
        matched_rows = counts["match_status_counts"].get("matched", 0)
        unmatched_rows = counts["row_count"] - matched_rows
        statistics.append({
            "pool": name,
            "project_id": counts["project_id"],
            "substrate_match_policy": counts["substrate_match_policy"],
            "native_export_rows": counts["row_count"],
            "matched_rows": matched_rows,
            "unmatched_rows": unmatched_rows,
            "activation_labeled_rows": counts["activation_labeled_rows"],
            "activation_labeled_matched_rows": counts["activation_labeled_matched_rows"],
            "activation_labeled_unmatched_rows": counts["activation_labeled_rows"] - counts["activation_labeled_matched_rows"],
            "missing_activation_rows": counts["row_count"] - counts["activation_labeled_rows"],
            "matched_pairs_all_rows": counts["matched_pair_count"],
            "activation_labeled_pair_count": counts["activation_labeled_pair_count"],
            "match_status_counts": json.dumps(counts["match_status_counts"], sort_keys=True),
            "source_sha256": counts["source_sha256"],
        })
        summary.append(
            f"| {name} | {counts['row_count']} | {matched_rows} | {unmatched_rows} | {counts['activation_labeled_rows']} | "
            f"{counts['activation_labeled_matched_rows']} | {counts['activation_labeled_pair_count']} |"
        )
    _write_csv(root / "matching-statistics.csv", list(statistics[0]), statistics)
    summary.extend([
        "", "Matching requires full molecular graph equivalence, preserving E/Z configuration, chirality, isotopes, charge, and radical state.",
        "Atom-map numbers, atom traversal, and substrate order do not distinguish identities. Connectivity keys support retrieval but do not prove a match.",
        "Pair counts describe substrate pairs matched by the current policy; they do not prove database completeness.",
        "Audit original calculation input coverage, database export completeness, and substrate matching coverage separately. A lower pair count does not establish missing data.",
        "Unmatched and unlabeled records are retained; see each pool's unmatched.csv for details.",
        "This table and matching-statistics.csv are offline statistics, not intelligent sampling inputs.",
    ])
    (root / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return {"root": str(root), "pools": {name: pool["adaptation"] for name, pool in manifest["pools"].items()}}

def _main_adapt_database(args: argparse.Namespace) -> int:
    print(json.dumps(adapt_database_collections(
        args.config, args.root, output_root=args.output_root,
    ), ensure_ascii=False, indent=2))
    return 0


def export_requested_cpu_costs(
    config_path: Path, *, source_roots: list[Path], live: bool = False,
    output_root: Path | None = None, adapter: ArtifactCostAdapter | None = None,
    workers: int = 4, resume: bool = False,
) -> dict[str, object]:
    """Export a CPU-only pair ledger without querying or changing reaction labels."""
    from tricycle_reaction_db import McpReactionDatabaseAdapter, ReactionFilterRequest

    from .cpu_times import LocalArtifactIndex, export_cpu_evidence

    if not 1 <= workers <= 8:
        raise ValueError("CPU export workers must be between 1 and 8")
    config_path = config_path.resolve()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    projects = config["projects"]
    names = [project["name"] for project in projects]
    if not names or len(set(names)) != len(names) or any(
        not name or Path(name).name != name or name in {".", ".."} for name in names
    ):
        raise ValueError("project names must be unique directory names")
    plan = {"projects": projects, "policy": "gaussian-job-cpu-only-v1", "dry_run": not live,
            "cpu_aggregation_policy": "sum-known-cpu-times-v1",
            "source_roots": [str(path.resolve()) for path in source_roots]}
    if not live:
        return plan
    if adapter is None:
        adapter = McpReactionDatabaseAdapter.from_env(Path.cwd() / ".env")
    root = (output_root or timestamped_run_directory(Path("artifacts/datasets"), "requested-cpu-costs")).resolve()
    if resume:
        manifest = json.loads((root / "manifest.json").read_text())
        if ((root / "request.toml").read_bytes() != config_path.read_bytes()
                or manifest["projects"] != projects or manifest["source_roots"] != plan["source_roots"]):
            raise ValueError("CPU export resume inputs do not match the existing request")
        manifest["status"] = "exporting-cpu"
        manifest["cpu_aggregation_policy"] = plan["cpu_aggregation_policy"]
    else:
        root.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(config_path, root / "request.toml")
        manifest = {**plan, "root": str(root), "pools": {}, "status": "exporting"}
    manifest_path = root / "manifest.json"
    def save() -> None:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    save()
    print("Indexing local artifact sources", flush=True)
    sources = LocalArtifactIndex(source_roots)
    for project in projects:
        folder = root / project["name"]
        folder.mkdir(exist_ok=True)
        catalog = folder / "artifact-catalog.jsonl"
        if not (resume and catalog.with_suffix(".receipt.json").exists()):
            print(f"Catalog: {project['name']}", flush=True)
            adapter.export_artifact_catalog(ReactionFilterRequest(project["project_id"]), catalog)
        manifest["pools"][project["name"]] = {
            "catalog": json.loads(catalog.with_suffix(".receipt.json").read_text())
        }
        save()
        print(f"Extracting CPU times: {project['name']}", flush=True)
        cpu = export_cpu_evidence(folder, project_id=project["project_id"], adapter=adapter,
                                  sources=sources, workers=workers)
        costs = append_requested_costs(folder, project_id=project["project_id"], append_collection=False)
        manifest["pools"][project["name"]].update({"cpu_evidence": cpu, "requested_costs": costs})
        save()
    manifest["status"] = "complete"
    combined: list[dict[str, object]] = []
    combined_columns: list[str] = []
    for project in projects:
        with (root / project["name"] / "requested-pair-costs.csv").open(newline="", encoding="utf-8") as handle:
            table = csv.DictReader(handle)
            combined_columns = ["pool", *(table.fieldnames or [])]
            combined.extend({"pool": project["name"], **row} for row in table)
    combined_path = root / "requested-pair-costs.csv"
    _write_csv(combined_path, combined_columns, combined)
    manifest["combined_ledger"] = {"path": str(combined_path), "sha256": _sha256(combined_path),
                                   "pair_count": len(combined)}
    save()
    (root / "README.md").write_text(
        "# Requested computation CPU costs\n\n"
        "Each project's requested-pair-costs.csv sums hash-verified Gaussian Job cpu time "
        "by input ene/diene IDs from database file notes, once per artifact file ID. "
        "Failed calculations and retries are included. Elapsed time is never added. "
        "CPU core-hours equal CPU seconds / 3600, without a core-count multiplier.\n\n"
        "Pair totals sum all known CPU contributions, including available footers from incomplete files. "
        "Missing CPU contributions do not suppress totals; missing counts and coverage status "
        "identify partial sums. With no known contribution the sum is zero, not a claim of zero use. "
        "Unassigned notes remain in unassigned-cost-files.jsonl. "
        "Files absent from the database and shared substrates without pair notes are outside pair totals. "
        "Database running_time_seconds are retained only as original evidence. "
        "No reaction labels, database values, or frozen snapshots were changed.\n",
        encoding="utf-8",
    )
    return manifest


def _main_cpu_costs(args: argparse.Namespace) -> int:
    result = export_requested_cpu_costs(
        args.config, source_roots=args.source_root, live=args.live,
        output_root=args.output_root, workers=args.workers, resume=args.resume,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "pools"}, indent=2))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    export = commands.add_parser("export")
    export.add_argument("--config", type=Path, required=True)
    export.add_argument("--output-root", type=Path)
    export.add_argument("--live", action="store_true")
    export.set_defaults(func=_main_export_database)
    adapt = commands.add_parser("adapt")
    adapt.add_argument("--config", type=Path, required=True)
    adapt.add_argument("--root", type=Path, required=True)
    adapt.add_argument("--output-root", type=Path)
    adapt.set_defaults(func=_main_adapt_database)
    costs = commands.add_parser("cpu-costs")
    costs.add_argument("--config", type=Path, required=True)
    costs.add_argument("--source-root", type=Path, action="append", default=[])
    costs.add_argument("--output-root", type=Path)
    costs.add_argument("--workers", type=int, default=4)
    costs.add_argument("--resume", action="store_true")
    costs.add_argument("--live", action="store_true")
    costs.set_defaults(func=_main_cpu_costs)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
