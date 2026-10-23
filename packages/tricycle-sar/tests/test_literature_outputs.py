"""Compact publication preserves scientific decisions and failure evidence."""

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from tricycle_core.toml import dump_toml

from tricycle_sar.literature_outputs import collect_round


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value) + "\n")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, dict, Path, Path]:
    bundle = tmp_path / "bundle"
    raw = bundle / "round-output"
    raw.mkdir(parents=True)
    result = tmp_path / "results"
    result.mkdir()
    pool = bundle / "pool.csv"
    pool.write_text("path_id,ene_id,diene_id\np1,e,d\np2,e,d\np3,e,d2\n")
    (raw / "predictions.csv").write_text(
        "path_id,ene_id,diene_id,prediction,member_std\np1,e,d,12.5,0.5\np2,e,d,13,0.7\np3,e,d2,18,1\n"
    )
    (raw / "model.joblib").write_bytes(b"true-label model fixture")
    details = {
        "parameters": {"alpha": 0.5, "ene_references": [1234], "diene_references": [5678]},
        "steps": [{"selected_ids": ['["e","d"]'], "pseudo_labels": {'["e","d"]': [12.5, 13]}}],
        "unused_pair_budget": 0,
    }
    write_json(raw / "selection.json", {
        "selected": [{"candidate_id": '["e","d"]', "payload": {"ene_bits": 1234}}],
        "remaining": [{"candidate_id": '["e","d2"]', "payload": {"route_member_predictions": [1, 2]}}],
        "metadata": {"sampling_details": details, "baseline": {"fingerprints": [1234]}},
    })
    write_json(raw / "selected-paths.json", ["p1", "p2"])
    write_json(raw / "sampling-input.json", {"large_internal_payload": [1234]})
    write_json(raw / "run.json", {
        "schema": "tricycle.regression-combination-round/v1", "status": "completed",
        "pool_paths": 3, "request": {"pool_csv": str(pool), "budget": 1},
        "selected_pair_ids": ['["e","d"]'], "selected_path_ids": ["p1", "p2"],
        "model_record": {"n_estimators": 500},
        "output_sha256": {p.name: digest(p) for p in raw.iterdir()},
    })
    dump_toml(result / "model-state.toml", {
        "status": "environment-installed", "initialization_attempts": [{"attempt": 1}, {"attempt": 2}],
    })
    (result / "model-pip-freeze.txt").write_text("package==1\n")
    (result / "stages").mkdir()
    (result / "stages/train.log").write_text("training evidence\n")
    return bundle, {"round_output": "round-output", "model": "souza_rf", "fold": 0}, result, raw


def verify_manifest(result: Path) -> dict:
    record = json.loads((result / "run.json").read_text())
    expected = {p.relative_to(result).as_posix() for p in result.rglob("*") if p.is_file() and p.name != "run.json"}
    # Diagnostic raw run.json is a separate file and must also be hashed.
    if (result / "diagnostics/round/run.json").exists():
        expected.add("diagnostics/round/run.json")
    assert set(record["output_sha256"]) == expected
    for name, value in record["output_sha256"].items():
        assert digest(result / name) == value
    return record


def test_default_publishes_one_selection_without_changing_predictions(workspace: Any) -> None:
    bundle, task, result, raw = workspace
    originals = {p.name: digest(p) for p in raw.iterdir()}
    collect_round(bundle, task, result, 0)
    assert {p.name for p in result.iterdir()} == {"run.json", "selection.json", "predictions.csv", "status.csv"}
    assert digest(result / "predictions.csv") == originals["predictions.csv"]
    selection = json.loads((result / "selection.json").read_text())
    assert selection["selected_path_ids"] == ["p1", "p2"]
    assert selection["details"]["parameters"] == {"alpha": 0.5}
    assert selection["details"]["steps"][0]["pseudo_labels"] == {'["e","d"]': [12.5, 13]}
    record = verify_manifest(result)
    assert "selected_path_ids" not in record and "selected_pair_ids" not in record
    assert record["retention"] == {"checkpoint": False, "diagnostics": False}
    assert {p.name: digest(p) for p in raw.iterdir()} == originals
    with pytest.raises(ValueError, match="immutable"):
        collect_round(bundle, task, result, 0)


def test_cgr_compact_checkpoint_and_execution_source_binding(workspace: Any) -> None:
    bundle, task, result, raw = workspace
    (raw / "model.joblib").rename(raw / "model.pt")
    source = json.loads((raw / "run.json").read_text())
    source["output_sha256"]["model.pt"] = source["output_sha256"].pop("model.joblib")
    write_json(raw / "run.json", source)
    binding = {"model": "chemprop_cgr_ensemble", "environment_model": "chemprop",
               "accelerator": "cuda", "source_sha256": "a" * 64}
    collect_round(bundle, {**task, **binding, "retain_checkpoint": True}, result, 0)
    assert digest(result / "model.pt") == digest(raw / "model.pt")
    assert verify_manifest(result)["execution_binding"] == binding


def test_opt_in_retains_exact_model_and_full_diagnostics(workspace: Any) -> None:
    bundle, task, result, raw = workspace
    collect_round(bundle, {**task, "retain_checkpoint": True, "retain_diagnostics": True}, result, 0)
    assert digest(result / "model.joblib") == digest(raw / "model.joblib")
    assert digest(result / "diagnostics/round/selection.json") == digest(raw / "selection.json")
    assert (result / "diagnostics/stages/train.log").exists()
    verify_manifest(result)


@pytest.mark.parametrize("corruption", ["hash", "selection", "checkpoint", "manifest"])
def test_invalid_results_fail_and_keep_diagnostics(workspace: Any, corruption: str) -> None:
    bundle, task, result, raw = workspace
    record = json.loads((raw / "run.json").read_text())
    if corruption == "hash":
        (raw / "predictions.csv").write_text("corrupted\n")
    elif corruption == "selection":
        record["selected_path_ids"] = ["p1"]
    elif corruption == "checkpoint":
        del record["output_sha256"]["model.joblib"]
        (raw / "model.joblib").unlink()
        task["retain_checkpoint"] = True
    else:
        del record["output_sha256"]["predictions.csv"]
    write_json(raw / "run.json", record)
    with pytest.raises(ValueError):
        collect_round(bundle, task, result, 0)
    status = next(csv.DictReader((result / "status.csv").open()))
    assert status["status"] == "failed" and status["failure_reason"] == "result_validation_failed"
    assert (result / "diagnostics/collection-error.json").exists()
    assert (result / "diagnostics/round/predictions.csv").exists()
    assert verify_manifest(result)["status"] == "failed"


def test_initialization_failure_keeps_retry_evidence(workspace: Any) -> None:
    bundle, task, result, _ = workspace
    task["round_output"] = "not-started"
    dump_toml(result / "model-state.toml", {
        "status": "failed", "failure_reason": "initialization_network_exhausted",
        "next_action": "retry_job", "initialization_attempts": [{"attempt": 1}, {"attempt": 2}, {"attempt": 3}],
    })
    collect_round(bundle, task, result, 1)
    status = next(csv.DictReader((result / "status.csv").open()))
    assert status["next_action"] == "retry_job" and status["initialization_retries"] == "2"
    assert (result / "diagnostics/model-state.toml").exists()
    assert verify_manifest(result)["status"] == "failed"


@pytest.mark.parametrize("altered", [False, True])
def test_recollection_binds_relocated_pool_to_original_hash(workspace: Any, altered: bool) -> None:
    bundle, task, result, raw = workspace
    record = json.loads((raw / "run.json").read_text())
    pool = bundle / "pool.csv"
    record["request"]["pool_csv"] = "/unavailable/remote/pool.csv"
    record["inputs"] = {record["request"]["pool_csv"]: digest(pool)}
    write_json(raw / "run.json", record)
    if altered:
        pool.write_text(pool.read_text().replace("p3", "different"))
        with pytest.raises(ValueError, match="recorded input hash"):
            collect_round(bundle, task, result, 0, pool_csv=pool)
    else:
        collect_round(bundle, task, result, 0, pool_csv=pool)
        assert verify_manifest(result)["request"]["pool_csv"] == "/unavailable/remote/pool.csv"
