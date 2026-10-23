from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from tricycle_reaction_db.native_costs import (
    CPU_COLUMNS,
    PAIR_CPU_COLUMNS,
    timing_metadata,
    write_native_pair_cpu_times,
)


def row(ident: str, **changes: str) -> dict[str, str]:
    return {
        "mapped_reaction_id": ident, "pair_id": "1+2", "ene_id": "1", "diene_id": "2",
        "substrate_match_status": "matched", "substrate_pair_key": "pair-key",
        "substrate_pair_reaction_count": "3",  # Includes an unexported reaction.
        **dict.fromkeys(CPU_COLUMNS, "5"), **dict.fromkeys(PAIR_CPU_COLUMNS, "7.5"),
        **changes,
    }


def collection(folder: Path, rows: list[dict[str, str]]) -> bytes:
    path = folder / "reaction-collection.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path.read_bytes()


def test_native_pair_cost_retains_one_summary_without_summing_profiles(tmp_path: Path) -> None:
    original = collection(tmp_path, [row("r1"), row("r1"), row("r2")])
    proof = write_native_pair_cpu_times(tmp_path, project_id="project")
    with (tmp_path / "native-pair-cpu-times.csv").open() as handle:
        ledger = list(csv.DictReader(handle))
    assert len(ledger) == 1
    assert ledger[0]["substrate_pair_total_cpu_time_hours"] == "7.5"
    assert ledger[0]["exported_profile_rows"] == "3"
    assert ledger[0]["exported_mapped_reaction_count"] == "2"
    assert ledger[0]["substrate_pair_reaction_count"] == "3"
    assert ledger[0]["cost_unit"] == "core_hours"
    assert (tmp_path / "reaction-collection.csv").read_bytes() == original
    assert proof == json.loads((tmp_path / "native-pair-cpu-times.receipt.json").read_text())


@pytest.mark.parametrize("change,match", [
    ({"substrate_pair_total_cpu_time_hours": "9"}, "inconsistent repeated"),
    ({"substrate_pair_total_cpu_time_hours": "nan"}, "invalid native CPU"),
    ({"total_cpu_time_hours": "-1"}, "invalid native CPU"),
    ({"substrate_pair_key": "other"}, "multiple native CPU keys"),
    ({"pair_id": "3+2", "ene_id": "3"}, "inconsistent substrate identities"),
])
def test_bad_native_summaries_fail_without_a_ledger(tmp_path: Path, change: dict, match: str) -> None:
    collection(tmp_path, [row("r1"), row("r2", **change)])
    with pytest.raises(ValueError, match=match):
        write_native_pair_cpu_times(tmp_path, project_id="project")
    assert not (tmp_path / "native-pair-cpu-times.csv").exists()


def test_missing_native_cpu_is_blank_and_explicit(tmp_path: Path) -> None:
    collection(tmp_path, [row("r1", substrate_pair_total_cpu_time_hours="")])
    proof = write_native_pair_cpu_times(tmp_path, project_id="project")
    assert proof["pairs_with_missing_cpu_time"] == 1
    with (tmp_path / "native-pair-cpu-times.csv").open() as handle:
        result = next(csv.DictReader(handle))
    assert result["substrate_pair_total_cpu_time_hours"] == ""
    assert result["cost_status"] == "missing-cpu-time"


def test_historical_schema_is_preserved_but_partial_native_schema_fails(tmp_path: Path) -> None:
    collection(tmp_path, [{"mapped_reaction_id": "r1"}])
    assert write_native_pair_cpu_times(tmp_path, project_id="project") is None
    collection(tmp_path, [{"mapped_reaction_id": "r1", "total_cpu_time_hours": "1"}])
    with pytest.raises(ValueError, match="incomplete native CPU"):
        write_native_pair_cpu_times(tmp_path, project_id="project")


def test_timing_metadata_distinguishes_cpu_hours_from_untyped_seconds() -> None:
    assert timing_metadata(CPU_COLUMNS)["timing_unit"] == "hours"
    assert timing_metadata(CPU_COLUMNS)["timing_basis"] == "cpu"
    assert timing_metadata(["total_running_time_seconds"])["timing_columns"] == {
        "total_running_time_seconds": {"unit": "seconds", "basis": "unspecified"},
    }
    assert timing_metadata(["total_cpu_time_hours", "total_running_time_seconds"])["timing_unit"] == "mixed"
