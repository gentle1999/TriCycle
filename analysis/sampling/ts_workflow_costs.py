"""Attribute recorded AutoDE TS Gaussian CPU costs to complete search workflows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seconds(rows: list[dict]) -> Decimal:
    return sum((Decimal(str(row["known_cpu_seconds"])) for row in rows), Decimal(0))


def _output_evidence(root: Path) -> dict:
    output = root / "output"
    if not (root / "transition_states").is_dir():
        raise ValueError(f"Missing source workflow directory: {root}")
    geometries = sorted(p for p in output.glob("TS*.xyz") if p.name != "TS_imag_mode.xyz")
    if len(geometries) > 1:
        raise ValueError(f"Multiple final TS outputs require an explicit allocation: {root}")
    energies_path = output / "energies.csv"
    if not output.exists():
        return {
            "outcome": "no-final-ts-exported",
            "output_directory_present": False,
            "energies_path": None,
            "energies_sha256": None,
            "final_ts": None,
        }
    with energies_path.open() as handle:
        next(handle)  # AutoDE metadata, followed by the actual CSV header.
        energies = list(csv.DictReader(handle, skipinitialspace=True))
    ts_rows = [row for row in energies if row["Species"].startswith("TS")]
    if {row["Species"] for row in ts_rows} != {p.stem for p in geometries}:
        raise ValueError(f"Final geometry and energy-table identities disagree: {root}")
    result = {
        "outcome": "final-ts-exported" if geometries else "no-final-ts-exported",
        "output_directory_present": True,
        "energies_path": str(energies_path),
        "energies_sha256": _sha(energies_path),
        "final_ts": None,
    }
    if geometries:
        geometry = geometries[0]
        lines = geometry.read_text().splitlines()
        atom_count = int(lines[0])
        coordinates = lines[2:]
        if atom_count <= 0 or len(coordinates) != atom_count:
            raise ValueError(f"Invalid final XYZ atom count: {geometry}")
        for line in coordinates:
            fields = line.split()
            if len(fields) != 4 or not all(math.isfinite(float(x)) for x in fields[1:]):
                raise ValueError(f"Invalid final XYZ coordinates: {geometry}")
        if len(ts_rows) != 1 or not math.isfinite(float(ts_rows[0]["E_opt"])):
            raise ValueError(f"Invalid final TS optimization energy: {energies_path}")
        result["final_ts"] = {
            "species": geometry.stem,
            "path": str(geometry),
            "sha256": _sha(geometry),
            "atom_count": atom_count,
            "xyz_comment": lines[1],
            "energy_row": ts_rows[0],
        }
    return result


def write_report(source_dir: Path, out_dir: Path) -> dict:
    """Read frozen task classifications and local final-output evidence."""
    source_dir = source_dir.resolve()
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {out_dir}")
    source = source_dir / "task-classification.jsonl"
    inventory = {
        name: digest
        for digest, name in (
            line.split("  ", 1)
            for line in (source_dir / "SHA256SUMS").read_text().splitlines()
        )
    }
    if _sha(source) != inventory[source.name]:
        raise ValueError(f"Classification checksum mismatch: {source}")
    with source.open() as handle:
        rows = [row for line in handle if (row := json.loads(line))["space"] == "autode"
                and row["included"]]
    if not rows:
        raise ValueError("No AutoDE TS Gaussian records")
    groups = defaultdict(list)
    for row in rows:
        prefix, separator, _ = row["source"].partition("/transition_states/")
        root = Path(prefix)
        identity = re.fullmatch(r"(\d{12})_(\d{12})_(\d+)", root.name)
        if not separator or not root.is_absolute() or identity is None:
            raise ValueError(f"Unrecognized workflow identity: {row['source']}")
        if row["input_pair_id"] != "+".join(identity.group(1, 2)):
            raise ValueError(f"Source path disagrees with database pair: {row['source']}")
        seconds = Decimal(str(row["known_cpu_seconds"]))
        if not seconds.is_finite() or seconds < 0:
            raise ValueError(f"Invalid CPU seconds: {row['artifact_file_id']}")
        groups[root].append(row)
    records = []
    for root, members in sorted(groups.items()):
        seconds = _seconds(members)
        stages = sorted({row["stage"] for row in members})
        records.append({
            "workflow_id": root.name,
            "workflow_path": str(root),
            "input_pair_id": members[0]["input_pair_id"],
            **_output_evidence(root),
            "known_cpu_seconds": str(seconds),
            "known_cpu_core_hours": float(seconds / 3600),
            "source_file_count": len(members),
            "source_artifact_ids": sorted(row["artifact_file_id"] for row in members),
            "missing_cpu_files": sum(row["cpu_timing_status"] != "complete" for row in members),
            "stages": {
                stage: {
                    "file_count": sum(row["stage"] == stage for row in members),
                    "known_cpu_seconds": str(_seconds(
                        [row for row in members if row["stage"] == stage]
                    )),
                } for stage in stages
            },
        })
    ids = [key for record in records for key in record["source_artifact_ids"]]
    total = _seconds(records)
    if len(ids) != len(set(ids)) or Counter(ids) != Counter(r["artifact_file_id"] for r in rows):
        raise ValueError("Source files were duplicated or omitted")
    if total != _seconds(rows):
        raise ValueError("Grouped CPU total does not reconcile with source")
    produced = [r for r in records if r["final_ts"] is not None]
    no_output = [r for r in records if r["final_ts"] is None]
    if not produced:
        raise ValueError("No final TS outputs available for acquisition-cost statistics")
    summary = {
        "schema": "tricycle.analysis.autode-ts-workflow-cost/v1",
        "scope": "Known CPU seconds from catalogued Gaussian tasks in each AutoDE transition_states branch.",
        "group_identity": "Source ene ID, diene ID, and product-path ID; one complete search workflow.",
        "output_identity": "Final output/TS*.xyz excluding TS_imag_mode.xyz, matched to energies.csv. This records workflow output, not a new scientific acceptance filter.",
        "failure_policy": "All recorded TS-search subtasks contribute, including failed and retried tasks. Workflows with no final TS retain their own costs; global failure amortization is reported separately.",
        "missing_policy": "Sum known CPU contributions; retain missing-file counts without imputation.",
        "exclusions": "Independent reactant/product calculations, ORCA and xTB time without verified aggregate CPU, wall time, model training/inference and agent overhead.",
        "source_classification": {"path": str(source), "sha256": _sha(source)},
        "analysis_code": {"path": str(Path(__file__).resolve()), "sha256": _sha(Path(__file__))},
        "workflow_count": len(records),
        "final_ts_count": len(produced),
        "workflows_without_final_ts": len(no_output),
        "workflows_without_output_directory": sum(not r["output_directory_present"] for r in records),
        "source_gaussian_files": len(ids),
        "missing_cpu_files": sum(r["missing_cpu_files"] for r in records),
        "all_workflow_core_hours": float(total / 3600),
        "producing_workflow_core_hours": float(_seconds(produced) / 3600),
        "no_output_workflow_core_hours": float(_seconds(no_output) / 3600),
        "mean_core_hours_per_attempt": float(total / 3600 / len(records)),
        "mean_direct_core_hours_per_exported_ts": float(_seconds(produced) / 3600 / len(produced)),
        "mean_failure_amortized_core_hours_per_exported_ts": float(total / 3600 / len(produced)),
        "validation": {
            "source_hash_verified": True,
            "all_files_counted_once": True,
            "exact_decimal_cpu_sum_conserved": True,
            "final_geometry_energy_identity_verified": True,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("per-ts-workflow-costs.jsonl", produced),
                         ("searches-without-final-ts.jsonl", no_output)):
        (out_dir / name).write_text("".join(json.dumps(r) + "\n" for r in subset))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "README.md").write_text(
        "# AutoDE complete TS-search CPU costs\n\n"
        "Each final TS is associated with the full recorded Gaussian CPU cost of its "
        "source search workflow, including path search, constrained optimization, "
        "Hessians, conformer searches, final optimization, displacement checks, and "
        "failed/retried subtasks. All reported CPU sections within each source log "
        "are already summed. CPU seconds are divided by 3600 without another core multiplier.\n\n"
        f"| Quantity | Value |\n| --- | ---: |\n"
        f"| Complete search attempts | {len(records):,} |\n"
        f"| Final exported TS structures | {len(produced):,} |\n"
        f"| Searches without a final TS | {len(no_output):,} |\n"
        f"| All known TS-search CPU core-hours | {total / 3600:,.6f} |\n"
        f"| CPU core-hours in searches producing a TS | {_seconds(produced) / 3600:,.6f} |\n"
        f"| CPU core-hours in searches without a TS | {_seconds(no_output) / 3600:,.6f} |\n"
        f"| Mean per attempted search, including unsuccessful searches | {total / 3600 / len(records):.6f} |\n"
        f"| Mean direct workflow cost per exported TS | {_seconds(produced) / 3600 / len(produced):.6f} |\n"
        f"| Mean cost per exported TS, amortizing all search failures | {total / 3600 / len(produced):.6f} |\n\n"
        "The per-TS records contain actual associated workflow costs. Global failure "
        "amortization is a dataset-level statistic; costs of other failed workflows "
        "are not silently assigned to a specific TS. A complete search includes all "
        "recorded stages for its reaction identity, not all product paths of a substrate pair.\n\n"
        "[Per-TS records](per-ts-workflow-costs.jsonl) · "
        "[Searches without a final TS](searches-without-final-ts.jsonl) · "
        "[Summary and validation](summary.json)\n\n"
        "Every final XYZ is linked by path and SHA-256 and matched to the workflow's "
        "energy table. Output identity means the TS selected and exported by AutoDE; "
        "it does not apply a new dataset-validity filter or count intermediate conformers "
        "as separate final TS outputs. Searches without an output directory are retained "
        "and explicitly flagged; absent output alone does not establish whether a search "
        "failed, was interrupted, or lost its final artifacts. Failure-amortized statistics "
        "include all searches without an observed final output.\n\n"
        "Coverage: all catalogued Gaussian TS-workflow files are counted exactly once, "
        "and their CPU sum reconciles exactly with the frozen task classification. "
        "Independent reactant/product calculations remain excluded under the requested "
        "TS-only scope. ORCA/xTB, model and agent time are not included; their aggregate "
        "CPU cost has not been established. Thus these are known Gaussian CPU costs, "
        "not complete end-to-end platform charges. Missing contributions remain explicit.\n\n"
        "This replaces the AutoDE per-internal-task accounting used in the earlier "
        "constrained-optimization/Hessian grouped report. Other methods' internal-task "
        "means are not directly comparable to this final-output statistic without "
        "matching their workflow/output identities. Sampling costs and trajectories are unchanged.\n\n"
        "Reproduce into a new output directory:\n\n```bash\n"
        "uv run python -m analysis.sampling.ts_workflow_costs \\\n"
        f"  --source-dir {source_dir} \\\n"
        "  --out-dir /path/to/new-report\n```\n"
    )
    (out_dir / "SHA256SUMS").write_text("".join(
        f"{_sha(path)}  {path.name}\n" for path in sorted(out_dir.iterdir()) if path.is_file()
    ))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_report(args.source_dir, args.out_dir), indent=2))


if __name__ == "__main__":
    main()
