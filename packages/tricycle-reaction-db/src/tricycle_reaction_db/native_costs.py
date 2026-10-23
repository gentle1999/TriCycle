"""Preserve database-native CPU units and one cost summary per substrate pair."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tricycle_core.io import file_sha256, write_delimited

CPU_COLUMNS = tuple(f"{stage}cpu_time_hours" for stage in (
    "reactants_", "transition_state_", "products_", "total_",
))
PAIR_CPU_COLUMNS = tuple(f"substrate_pair_{column}" for column in CPU_COLUMNS)
PAIR_COLUMNS = ("substrate_pair_key", "substrate_pair_reaction_count", *PAIR_CPU_COLUMNS)


def timing_metadata(columns: Sequence[str]) -> dict[str, Any]:
    """Describe column units without converting or guessing elapsed/CPU time."""
    units = {
        column: "hours" if column.endswith("_cpu_time_hours") else "seconds"
        for column in columns
        if column.endswith(("_cpu_time_hours", "_running_time_seconds"))
    }
    distinct = set(units.values())
    return {
        "timing_unit": next(iter(distinct)) if len(distinct) == 1 else (
            "mixed" if distinct else "unspecified"
        ),
        "timing_basis": "cpu" if units and all(
            column.endswith("_cpu_time_hours") for column in units
        ) else "column-specific",
        "timing_columns": {
            column: {"unit": unit, "basis": "cpu" if unit == "hours" else "unspecified"}
            for column, unit in units.items()
        },
    }


def write_native_pair_cpu_times(folder: Path, *, project_id: str) -> dict[str, Any] | None:
    """Validate repeated pair summaries and retain one, never sum reaction rows.

    Exports without the native CPU schema remain readable as historical data.
    Partial schemas, inconsistent summaries and ambiguous pair/key bindings fail.
    Missing CPU values remain blank; source collections are never rewritten.
    """
    collection = folder / "reaction-collection.csv"
    with collection.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        rows = list(reader)
    required = set(CPU_COLUMNS + PAIR_COLUMNS)
    if not required.intersection(columns):
        return None
    if not required.issubset(columns):
        raise ValueError(f"incomplete native CPU timing schema: {sorted(required - set(columns))}")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    pair_keys: dict[str, str] = {}
    for row in rows:
        key = row["substrate_pair_key"].strip()
        if not key:
            raise ValueError("native CPU summary has no substrate_pair_key")
        for column in CPU_COLUMNS + PAIR_CPU_COLUMNS:
            value = row[column]
            if value.strip() and (not math.isfinite(float(value)) or float(value) < 0):
                raise ValueError(f"invalid native CPU hours: {column}")
        if row["substrate_match_status"] == "matched":
            pair = row["pair_id"]
            if not pair or pair != f"{row['ene_id']}+{row['diene_id']}":
                raise ValueError("native CPU summary has inconsistent substrate identities")
            if pair in pair_keys and pair_keys[pair] != key:
                raise ValueError("multiple native CPU keys map to one substrate pair")
            pair_keys[pair] = key
        groups[key].append(row)
    ledger = []
    for key, group in sorted(groups.items()):
        first = group[0]
        if len({tuple(row[column] for column in PAIR_COLUMNS) for row in group}) != 1:
            raise ValueError(f"inconsistent repeated native CPU summary: {key}")
        identities = {(r["pair_id"], r["ene_id"], r["diene_id"], r["substrate_match_status"])
                      for r in group}
        if len(identities) != 1:
            raise ValueError("native CPU key maps to inconsistent substrate identities")
        count = int(first["substrate_pair_reaction_count"])
        exported_count = len({r["mapped_reaction_id"] for r in group})
        if count < exported_count:
            raise ValueError("native pair reaction count is smaller than exported reaction IDs")
        ledger.append({
            "project_id": project_id,
            **{column: first[column] for column in (
                "pair_id", "ene_id", "diene_id", "substrate_match_status", *PAIR_COLUMNS,
            )},
            "exported_profile_rows": len(group),
            "exported_mapped_reaction_count": exported_count,
            "cost_unit": "core_hours",
            "cost_status": "available" if first["substrate_pair_total_cpu_time_hours"].strip()
            else "missing-cpu-time",
        })
    destination = folder / "native-pair-cpu-times.csv"
    fields = ["project_id", "pair_id", "ene_id", "diene_id", "substrate_match_status",
              *PAIR_COLUMNS, "exported_profile_rows", "exported_mapped_reaction_count",
              "cost_unit", "cost_status"]
    write_delimited(destination, fields, ledger)
    receipt = {
        "policy": "database-native-pair-cpu-hours-v1", "project_id": project_id,
        "source_sha256": file_sha256(collection), "sha256": file_sha256(destination),
        "source_rows": len(rows), "pair_count": len(ledger),
        "matched_pair_count": len(pair_keys),
        "pairs_with_missing_cpu_time": sum(r["cost_status"] != "available" for r in ledger),
        "cost_column": "substrate_pair_total_cpu_time_hours", "cost_unit": "core_hours",
        "aggregation": "retain one identical database summary per native pair key; no row summation",
        "scope": "exported pairs only; cross-pair shared-file deduplication is not established",
        "database_count_scope": "native pair reaction count can include reactions absent from labeled export",
    }
    destination.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
