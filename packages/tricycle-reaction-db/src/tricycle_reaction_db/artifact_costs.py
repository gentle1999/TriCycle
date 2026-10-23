"""Account for all recorded input-pair attempts independently of reaction labels."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tricycle_core.io import file_sha256, write_delimited

_INPUT = re.compile(r"^Input (ene|diene):[ \t]*id=([0-9]+)(?:[ \t]*;[^\r\n]*)?[ \t\r]*$", re.MULTILINE)
_COLUMNS = [
    "requested_file_count", "requested_missing_timing_count",
    "requested_known_running_time_seconds", "requested_total_running_time_seconds",
    "requested_missing_cpu_time_count", "requested_known_cpu_time_seconds",
    "requested_total_cpu_time_seconds", "requested_total_core_hours", "requested_cost_status",
]


def _input_pair(notes: object) -> tuple[str, str] | None:
    if notes is None or notes == "":
        return None
    if not isinstance(notes, str):
        raise ValueError("artifact notes must be text or null")
    matches = _INPUT.findall(notes)
    if len(re.findall(r"^Input (?:ene|diene):", notes, re.MULTILINE)) != len(matches):
        return None
    values = {role: [str(int(ident)).zfill(12) for key, ident in matches if key == role]
              for role in ("ene", "diene")}
    # Conflicting, repeated, or partial attribution is not resolved by guessing.
    if any(len(values[role]) != 1 for role in values):
        return None
    return values["ene"][0], values["diene"][0]


def append_requested_costs(
    folder: Path, *, project_id: str, append_collection: bool = True,
) -> dict[str, Any]:
    """Create a pair ledger and append its values to structurally matched rows.

    Notes identify the original calculation input pair only. They never change
    a reaction's structural identity or supply/duplicate a training label.
    Only independently verified CPU evidence supplies CPU totals/core-hours.
    Database running times remain separate, never used as a CPU fallback.
    Pair totals sum all known CPU contributions even when some are missing;
    missing counts and coverage status remain independent of the sum.
    """
    source = folder / "artifact-catalog.jsonl"
    receipt = json.loads(source.with_suffix(".receipt.json").read_text(encoding="utf-8"))
    if (receipt.get("project_id") != project_id
            or receipt.get("sha256") != file_sha256(source)
            or receipt.get("filters") != {"project_id": project_id}):
        raise ValueError("artifact catalog does not match its unfiltered project receipt")
    cpu_source = folder / "artifact-cpu-times.jsonl"
    cpu_records: dict[str, dict[str, Any]] = {}
    if cpu_source.exists():
        cpu_receipt = json.loads(cpu_source.with_suffix(".receipt.json").read_text())
        if (cpu_receipt.get("project_id") != project_id
                or cpu_receipt.get("sha256") != file_sha256(cpu_source)
                or cpu_receipt.get("source_catalog_sha256") != file_sha256(source)
                or cpu_receipt.get("policy") != "gaussian-job-cpu-only-v1"):
            raise ValueError("CPU evidence does not match its project/catalog receipt")
        for line in cpu_source.read_text().splitlines():
            row = json.loads(line)
            if row["id"] in cpu_records or row.get("project_id") != project_id:
                raise ValueError("CPU evidence contains repeated or cross-project files")
            cpu_records[row["id"]] = row
        if len(cpu_records) != cpu_receipt.get("file_count"):
            raise ValueError("CPU evidence count does not match its receipt")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen: dict[str, dict[str, Any]] = {}
    unassigned: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    ignored = duplicates = count = 0
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            count += 1
            item = json.loads(line)
            if not isinstance(item, dict) or item.get("project_id") != project_id:
                raise ValueError("artifact catalog contains a different project")
            ident = item.get("id")
            if not isinstance(ident, str) or not ident:
                raise ValueError("artifact catalog contains an invalid file ID")
            if ident in seen:
                if seen[ident] != item:
                    raise ValueError(f"conflicting artifact records: {ident}")
                duplicates += 1
                continue
            seen[ident] = item
            if not {"artifact_kind", "notes", "running_time_seconds"} <= item.keys():
                raise ValueError("artifact catalog lacks required accounting fields")
            if item.get("artifact_kind") != "calculation_output":
                ignored += 1
                continue
            seconds = item.get("running_time_seconds")
            if seconds is not None and (
                isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds < 0
            ):
                raise ValueError(f"invalid artifact running_time_seconds: {ident}")
            pair = _input_pair(item.get("notes"))
            cpu = cpu_records.get(ident)
            if cpu is not None:
                if cpu.get("content_sha256") != item.get("content_sha256"):
                    raise ValueError("CPU evidence belongs to different artifact bytes")
                for field in ("cpu_time_seconds", "known_cpu_time_seconds"):
                    value = cpu.get(field)
                    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                              or not math.isfinite(value) or value < 0):
                        raise ValueError(f"invalid CPU evidence field: {field}")
                if cpu.get("known_cpu_time_seconds") is None or (
                    cpu.get("cpu_time_seconds") is not None and (
                        cpu["cpu_time_seconds"] != cpu["known_cpu_time_seconds"]
                        or cpu.get("cpu_timing_status") != "complete"
                        or cpu.get("cpu_time_policy") != "gaussian-job-cpu-only-v1"
                    )
                ):
                    raise ValueError("CPU evidence has inconsistent total, subtotal, or extraction policy")
            record = {**item, "input_pair_id": "+".join(pair) if pair else "",
                      "cpu_time_seconds": cpu.get("cpu_time_seconds") if cpu else None,
                      "known_cpu_time_seconds": cpu.get("known_cpu_time_seconds", 0) if cpu else 0,
                      "cpu_timing_status": cpu.get("cpu_timing_status") if cpu else "cpu-evidence-unavailable",
                      "attribution_status": "notes-input-pair" if pair else "unassigned-notes"}
            evidence.append(record)
            if pair is None:
                unassigned.append(record)
            else:
                groups[pair].append(record)
    if count != receipt.get("row_count"):
        raise ValueError("artifact catalog count does not match its receipt")
    if not cpu_records.keys() <= seen.keys():
        raise ValueError("CPU evidence contains files absent from the catalog")

    ledger: dict[str, dict[str, Any]] = {}
    for (ene, diene), files in sorted(groups.items()):
        missing = sum(item["running_time_seconds"] is None for item in files)
        known = math.fsum(item["running_time_seconds"] for item in files
                          if item["running_time_seconds"] is not None)
        missing_cpu = sum(item["cpu_time_seconds"] is None for item in files)
        known_cpu = math.fsum(item["known_cpu_time_seconds"] for item in files)
        pair_id = f"{ene}+{diene}"
        ledger[pair_id] = {
            "project_id": project_id, "pair_id": pair_id, "ene_id": ene, "diene_id": diene,
            "requested_file_count": len(files), "requested_missing_timing_count": missing,
            "requested_known_running_time_seconds": known,
            "requested_total_running_time_seconds": "" if missing else known,
            "requested_missing_cpu_time_count": missing_cpu,
            "requested_known_cpu_time_seconds": known_cpu,
            "requested_total_cpu_time_seconds": known_cpu,
            "requested_total_core_hours": known_cpu / 3600,
            "requested_cost_status": "missing-cpu-time" if missing_cpu else "complete-recorded-cpu-time",
            "artifact_file_ids": json.dumps(sorted(item["id"] for item in files)),
            "ingestion_status_counts": json.dumps(dict(Counter(
                item.get("ingestion_status") or "unknown" for item in files)), sort_keys=True),
        }
    ledger_path = folder / "requested-pair-costs.csv"
    write_delimited(ledger_path, ["project_id", "pair_id", "ene_id", "diene_id", *_COLUMNS,
                                 "artifact_file_ids", "ingestion_status_counts"], list(ledger.values()))
    for name, records in (("requested-cost-files.jsonl", evidence),
                          ("unassigned-cost-files.jsonl", unassigned)):
        with (folder / name).open("w", encoding="utf-8") as handle:
            for item in records:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    collection = folder / "reaction-collection.csv"
    columns: list[str] = []
    rows: list[dict[str, Any]] = []
    if append_collection:
        with collection.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or [])
            rows = list(reader)
    if set(columns) & set(_COLUMNS):
        raise ValueError("collection already contains requested cost columns; replay adaptation first")
    for row in rows:
        cost = ledger.get(row["pair_id"]) if row["substrate_match_status"] == "matched" else None
        row.update({column: cost[column] if cost else "" for column in _COLUMNS})
        if cost is None:
            row["requested_cost_status"] = (
                "no-attributed-files" if row["substrate_match_status"] == "matched" else "unmatched-reaction"
            )
    if append_collection:
        write_delimited(collection, columns + _COLUMNS, rows)
        write_delimited(folder / "unmatched.csv", columns + _COLUMNS,
                        [row for row in rows if row["substrate_match_status"] != "matched"])
    result: dict[str, Any] = {
        "policy": "input-pair-artifact-notes-v1", "project_id": project_id,
        "source_sha256": file_sha256(source), "pair_count": len(ledger),
        "calculation_file_count": len(evidence), "unassigned_file_count": len(unassigned),
        "ignored_non_calculation_file_count": ignored, "duplicate_file_count": duplicates,
        "pairs_with_missing_timing": sum(bool(row["requested_missing_timing_count"]) for row in ledger.values()),
        "pairs_with_complete_cpu_time": sum(not row["requested_missing_cpu_time_count"] for row in ledger.values()),
        "cpu_aggregation_policy": "sum-known-cpu-times-v1",
        "pairs_with_summed_cpu_time": len(ledger),
        "timing_basis": "CPU-only Gaussian Job cpu time; database running times are separate and untrusted for CPU accounting",
        "core_hour_conversion": "verified CPU seconds / 3600; no core multiplier and no elapsed time",
        "cpu_evidence_sha256": file_sha256(cpu_source) if cpu_source.exists() else None,
        "deduplication": "project-scoped artifact file ID, never filename or content hash",
        "accounting_scope": "all catalogued calculation outputs with unique input-pair notes; all ingestion statuses",
        "coverage_limit": "unassigned files and calculations absent from the database cannot be charged to a pair",
        "profile_policy": "pair costs repeat on profile rows; charge once per project and pair",
        "ledger_sha256": file_sha256(ledger_path),
        "collection_sha256": file_sha256(collection) if append_collection else None,
    }
    (folder / "requested-costs.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
