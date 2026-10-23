from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from tricycle_reaction_db import (
    McpReactionDatabaseAdapter,
    ReactionDatabaseMcpConfig,
    ReactionDatabaseMcpError,
    ReactionFilterRequest,
)
from tricycle_reaction_db.artifact_costs import _input_pair, append_requested_costs
from tricycle_reaction_db.cpu_times import (
    LocalArtifactIndex,
    export_cpu_evidence,
    gaussian_cpu_time,
    original_log_cpu_time,
)


def log(cpu: str = "22.5", elapsed: str = "1.6", termination: str = "Normal") -> bytes:
    timing = (f" Job cpu time: 0 days 0 hours 0 minutes {cpu} seconds.\n"
              f" Elapsed time: 0 days 0 hours 0 minutes {elapsed} seconds.\n")
    if termination == "Error":
        body = " Error termination request processed by link 9999.\n Error termination via Lnk1e in g16/l9999.exe\n" + timing
    else:
        body = timing + " Normal termination of Gaussian 16\n"
    return ("Entering Gaussian System\n" + body).encode()


@pytest.mark.parametrize("termination", ["Normal", "Error"])
def test_cpu_excludes_elapsed_even_for_failed_jobs(termination: str) -> None:
    result = gaussian_cpu_time(log(termination=termination))
    assert result["cpu_time_seconds"] == 22.5
    assert result["elapsed_time_seconds"] == 1.6


def test_multiple_jobs_sum_cpu_once_and_truncation_preserves_lower_bound() -> None:
    assert gaussian_cpu_time(log() + log("30.0"))["cpu_time_seconds"] == 52.5
    assert gaussian_cpu_time(log() + log("30.0", termination="Error"))["cpu_time_seconds"] == 52.5
    partial = gaussian_cpu_time(log() + b"Entering Gaussian System\ncalculation in progress\n")
    assert partial["cpu_time_seconds"] is None
    assert partial["known_cpu_time_seconds"] == 22.5
    assert gaussian_cpu_time(b"Elapsed time: 0 days 0 hours 1 minutes 2.0 seconds.\n")["cpu_time_seconds"] is None
    incomplete = gaussian_cpu_time(log() + b"Error termination via Lnk1e\n")
    assert incomplete["cpu_time_seconds"] is None
    assert incomplete["known_cpu_time_seconds"] == 22.5


def artifact(ident: str, *, pair: str = "1", seconds: float | None = 24.1) -> dict:
    content = log()
    return {"id": ident, "project_id": "project", "original_filename": "same.log",
            "artifact_kind": "calculation_output", "running_time_seconds": seconds,
            "notes": f"Input ene: id={pair}; SMILES=C=C\nInput diene: id=2",
            "ingestion_status": "failed", "content_sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content)}


def catalog(folder: Path, items: list[dict]) -> None:
    path = folder / "artifact-catalog.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    path.with_suffix(".receipt.json").write_text(json.dumps({
        "project_id": "project", "filters": {"project_id": "project"}, "row_count": len(items),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }))


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_cpu_ledger_includes_retries_and_unlabeled_pairs_without_profile_double_count(tmp_path: Path) -> None:
    items = [artifact("success"), artifact("retry"), artifact("unlabeled", pair="3")]
    catalog(tmp_path, items)
    source = tmp_path / "local"
    source.mkdir()
    (source / "same.log").write_bytes(log())

    class Reader:
        def download_artifact_bytes(self, **kwargs: object) -> bytes:
            raise AssertionError("verified local bytes should avoid network")

    export_cpu_evidence(tmp_path, project_id="project", adapter=Reader(), sources=LocalArtifactIndex([source]))
    first_evidence = (tmp_path / "artifact-cpu-times.jsonl").read_bytes()
    export_cpu_evidence(tmp_path, project_id="project", adapter=Reader(), sources=LocalArtifactIndex([]))
    assert (tmp_path / "artifact-cpu-times.jsonl").read_bytes() == first_evidence
    collection = tmp_path / "reaction-collection.csv"
    collection.write_text("pair_id,substrate_match_status,energy\n000000000001+000000000002,matched,10\n"
                          "000000000001+000000000002,matched,12\n")
    result = append_requested_costs(tmp_path, project_id="project")
    ledger = read_rows(tmp_path / "requested-pair-costs.csv")
    assert len(ledger) == 2
    assert ledger[0]["requested_total_cpu_time_seconds"] == "45.0"
    assert float(ledger[0]["requested_total_core_hours"]) == 45 / 3600
    assert ledger[0]["requested_total_running_time_seconds"] == "48.2"
    rows = read_rows(collection)
    assert [row["energy"] for row in rows] == ["10", "12"]
    assert all(row["requested_total_cpu_time_seconds"] == "45.0" for row in rows)
    assert result["pairs_with_complete_cpu_time"] == 2


def test_deduplication_and_missing_notes_and_times_are_explicit(tmp_path: Path) -> None:
    first = artifact("one")
    catalog(tmp_path, [first, first, artifact("two", seconds=None), {**artifact("unassigned"), "notes": None}])
    result = append_requested_costs(tmp_path, project_id="project", append_collection=False)
    row = read_rows(tmp_path / "requested-pair-costs.csv")[0]
    assert row["requested_file_count"] == "2"
    assert row["requested_known_running_time_seconds"] == "24.1"
    assert row["requested_total_running_time_seconds"] == ""
    assert float(row["requested_total_cpu_time_seconds"]) == 0
    assert float(row["requested_total_core_hours"]) == 0
    assert row["requested_missing_cpu_time_count"] == "2"
    assert row["requested_cost_status"] == "missing-cpu-time"
    assert result["duplicate_file_count"] == 1
    assert result["unassigned_file_count"] == 1


@pytest.mark.parametrize("missing_kind", ["unavailable", "orca", "partial"])
def test_missing_cpu_contributions_do_not_suppress_pair_totals(tmp_path: Path, missing_kind: str) -> None:
    complete = log()
    incomplete = {
        "unavailable": b"unavailable output",
        "orca": b"* O   R   C   A *\nTOTAL RUN TIME: 1 minutes\n",
        "partial": log("30.0") + b"Entering Gaussian System\ncalculation in progress\n",
    }[missing_kind]
    items = []
    for ident, content in (("complete", complete), ("incomplete", incomplete)):
        item = {**artifact(ident), "original_filename": f"{ident}.log",
                "content_sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}
        items.append(item)
        if ident == "complete" or missing_kind != "unavailable":
            (tmp_path / item["original_filename"]).write_bytes(content)
    catalog(tmp_path, items)

    class Reader:
        def download_artifact_bytes(self, **kwargs: object) -> bytes:
            raise RuntimeError("source unavailable")

    export_cpu_evidence(tmp_path, project_id="project", adapter=Reader(), sources=LocalArtifactIndex([tmp_path]))
    collection = tmp_path / "reaction-collection.csv"
    collection.write_text("pair_id,substrate_match_status\n000000000001+000000000002,matched\n")
    result = append_requested_costs(tmp_path, project_id="project")
    expected = 52.5 if missing_kind == "partial" else 22.5
    for path in (tmp_path / "requested-pair-costs.csv", collection):
        row = read_rows(path)[0]
        assert float(row["requested_total_cpu_time_seconds"]) == expected
        assert float(row["requested_total_core_hours"]) == expected / 3600
        assert float(row["requested_known_cpu_time_seconds"]) == expected
        assert row["requested_missing_cpu_time_count"] == "1"
        assert row["requested_cost_status"] == "missing-cpu-time"
    assert result["pairs_with_complete_cpu_time"] == 0
    assert result["pairs_with_summed_cpu_time"] == 1
    assert result["cpu_aggregation_policy"] == "sum-known-cpu-times-v1"


@pytest.mark.parametrize("notes", [None, "Input ene: id=1", "Input ene: id=1\nInput ene: id=3\nInput diene: id=2"])
def test_incomplete_and_conflicting_notes_are_not_guessed(notes: str | None) -> None:
    assert _input_pair(notes) is None


@pytest.mark.parametrize("value", [-1, True, float("inf"), "1"])
def test_invalid_times_fail(tmp_path: Path, value: object) -> None:
    catalog(tmp_path, [{**artifact("a"), "running_time_seconds": value}])
    with pytest.raises(ValueError, match="running_time_seconds"):
        append_requested_costs(tmp_path, project_id="project", append_collection=False)


def test_local_name_match_requires_hash_and_missing_source_is_recorded(tmp_path: Path) -> None:
    catalog(tmp_path, [artifact("one")])
    (tmp_path / "same.log").write_bytes(log("99.9"))

    class Reader:
        def download_artifact_bytes(self, **kwargs: object) -> bytes:
            raise RuntimeError("source unavailable")

    result = export_cpu_evidence(tmp_path, project_id="project", adapter=Reader(), sources=LocalArtifactIndex([tmp_path]))
    assert result["complete_file_count"] == 0
    assert json.loads((tmp_path / "artifact-cpu-times.jsonl").read_text())["cpu_timing_status"] == "source-unavailable"
    previous = (tmp_path / "artifact-cpu-times.jsonl").read_bytes()
    (tmp_path / "same.log").write_bytes(log())
    retried = export_cpu_evidence(tmp_path, project_id="project", adapter=Reader(), sources=LocalArtifactIndex([tmp_path]))
    assert retried["complete_file_count"] == 1
    assert (tmp_path / "artifact-cpu-times.attempt-1.jsonl").read_bytes() == previous


def test_orca_wall_runtime_is_not_reported_as_cpu() -> None:
    result = original_log_cpu_time(b"* O   R   C   A *\n%pal nprocs 16\nTOTAL RUN TIME: 0 days 0 hours 1 minutes 0 seconds 0 msec\n")
    assert result["cpu_time_seconds"] is None
    assert result["cpu_timing_status"] == "cpu-time-not-reported"


def test_mcp_download_requests_complete_large_file_and_checks_integrity() -> None:
    import base64

    adapter = McpReactionDatabaseAdapter(ReactionDatabaseMcpConfig(
        endpoint_url="https://example.invalid/mcp", token="unused",
    ))
    content = b"x" * (1024 * 1024)
    result = {"artifact_id": "file", "size_bytes": len(content),
              "content_sha256": hashlib.sha256(content).hexdigest(),
              "content_base64": base64.b64encode(content).decode()}
    with patch("tricycle_reaction_db.mcp_adapter._McpTransport.call_tool", return_value=result) as call:
        assert adapter.download_artifact_bytes(project_id="project", artifact_id="file", size_bytes=len(content)) == content
    assert call.call_args.args[1] == {"project_id": "project", "artifact_id": "file"}


def test_cpu_export_batches_missing_local_sources(tmp_path: Path) -> None:
    catalog(tmp_path, [artifact("one"), artifact("two")])
    calls = []

    class Reader:
        def download_artifact_bytes(self, **kwargs: object) -> bytes:
            raise AssertionError("remote files should be batched")

        def download_artifact_batch_bytes(self, *, project_id: str, artifacts: dict[str, int]) -> dict[str, bytes]:
            calls.append((project_id, artifacts))
            return {ident: log() for ident in artifacts}

    result = export_cpu_evidence(tmp_path, project_id="project", adapter=Reader(), sources=LocalArtifactIndex([]))
    assert result["complete_file_count"] == 2
    assert len(calls) == 1
    assert set(calls[0][1]) == {"one", "two"}


def test_catalog_pagination_keeps_failed_files_and_rejects_project_leak(tmp_path: Path) -> None:
    adapter = McpReactionDatabaseAdapter(ReactionDatabaseMcpConfig(
        endpoint_url="https://example.invalid/mcp", token="unused", page_size=1,
    ))
    def response(item: dict, offset: int) -> dict:
        return {"ArtifactQueryService": {"list_artifacts": {
            "items": [item], "page": {"offset": offset, "total": 2, "limit": 1}}}}
    with patch.object(adapter._transport, "compose_query", side_effect=[response(artifact("one"), 0), response(artifact("two"), 1)]) as query:
        result = adapter.export_artifact_catalog(ReactionFilterRequest("project"), tmp_path / "catalog.jsonl")
    assert result["row_count"] == 2
    assert "ingestion_status:" not in query.call_args.args[1]
    assert "reaction_smarts" not in query.call_args.args[1]
    with patch.object(adapter._transport, "compose_query", return_value=response({**artifact("bad"), "project_id": "other"}, 0)), pytest.raises(ReactionDatabaseMcpError, match="different project"):
        adapter.export_artifact_catalog(ReactionFilterRequest("project"), tmp_path / "bad.jsonl")
    assert not (tmp_path / "bad.jsonl").exists()


@pytest.mark.parametrize("bad", ["duplicate", "total-change", "empty-page", "wrong-offset"])
def test_catalog_rejects_unstable_or_incomplete_pages(tmp_path: Path, bad: str) -> None:
    adapter = McpReactionDatabaseAdapter(ReactionDatabaseMcpConfig(
        endpoint_url="https://example.invalid/mcp", token="unused", page_size=1,
    ))
    pages = [
        {"items": [artifact("one")], "page": {"total": 2, "offset": 0, "limit": 1}},
        {"items": [artifact("one" if bad == "duplicate" else "two")],
         "page": {"total": 3 if bad == "total-change" else 2,
                  "offset": 0 if bad == "wrong-offset" else 1, "limit": 1}},
    ]
    if bad == "empty-page":
        pages[1]["items"] = []
    destination = tmp_path / "catalog.jsonl"
    destination.write_text("previous verified data")
    with patch.object(adapter._transport, "compose_query", side_effect=[
        {"ArtifactQueryService": {"list_artifacts": page}} for page in pages
    ]), pytest.raises(ReactionDatabaseMcpError):
        adapter.export_artifact_catalog(ReactionFilterRequest("project"), destination)
    assert destination.read_text() == "previous verified data"


def test_catalog_and_cpu_hashes_are_verified_before_accounting(tmp_path: Path) -> None:
    catalog(tmp_path, [artifact("one")])
    with (tmp_path / "artifact-catalog.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="receipt"):
        append_requested_costs(tmp_path, project_id="project", append_collection=False)


def test_cpu_export_plan_does_not_touch_logs_or_database(tmp_path: Path) -> None:
    from tricycle_reaction_db.pools import export_requested_cpu_costs

    config = tmp_path / "request.toml"
    config.write_text('[[projects]]\nname="example"\nproject_id="project"\n')
    plan = export_requested_cpu_costs(config, source_roots=[tmp_path / "absent"])
    assert plan["dry_run"] is True
