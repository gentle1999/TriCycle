"""Validate regression workspaces and publish compact SAR worker results."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import tomllib
from pathlib import Path


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _validate(root: Path, record: dict, pool_csv: Path | None = None) -> dict:
    if record.get("status") != "completed":
        raise ValueError("Successful regression task has no completed run record")
    hashes = record["output_sha256"]
    required = {"predictions.csv", "selection.json", "selected-paths.json"}
    if not required <= hashes.keys():
        raise ValueError("Regression output manifest is incomplete")
    for name, digest in hashes.items():
        path = root / name
        if Path(name).name != name or path.is_symlink():
            raise ValueError("Unsafe regression output")
        if _digest(path) != digest:
            raise ValueError(f"Regression output hash mismatch: {name}")
    with (root / "predictions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != record["pool_paths"] or len({row["path_id"] for row in rows}) != len(rows):
        raise ValueError("Regression prediction coverage differs")
    for row in rows:
        if not all(math.isfinite(float(row[key])) for key in ("prediction", "member_std")):
            raise ValueError("Nonfinite regression output")
        if float(row["member_std"]) < 0:
            raise ValueError("Negative regression disagreement")
    original_pool = record["request"]["pool_csv"]
    if pool_csv is not None and _digest(pool_csv) != record.get("inputs", {}).get(original_pool):
        raise ValueError("Relocated pool differs from the recorded input hash")
    with (pool_csv or Path(original_pool)).open(newline="") as stream:
        pool = list(csv.DictReader(stream))

    def identity(row: dict) -> tuple[str, str, str]:
        return row["path_id"], row["ene_id"], row["diene_id"]

    if {identity(row) for row in pool} != {identity(row) for row in rows}:
        raise ValueError("Prediction identities differ from pool")
    selection = json.loads((root / "selection.json").read_text())
    selected = [c["candidate_id"] for c in selection["selected"]]
    selected_pairs = set(selected)
    pool_pairs = {json.dumps([r["ene_id"], r["diene_id"]], separators=(",", ":")) for r in pool}
    if len(selected) != len(selected_pairs) or not selected_pairs <= pool_pairs:
        raise ValueError("Selected pairs are duplicated or outside the pool")
    if selected != record["selected_pair_ids"] or len(selected) > record["request"]["budget"]:
        raise ValueError("Selected pairs differ from the round record or budget")
    expected = [r["path_id"] for r in pool
                if json.dumps([r["ene_id"], r["diene_id"]], separators=(",", ":")) in selected_pairs]
    if expected != record["selected_path_ids"] or expected != json.loads((root / "selected-paths.json").read_text()):
        raise ValueError("Selected paths do not expand selected pairs")
    details = selection["metadata"]["sampling_details"]
    parameters = details.get("parameters", {})
    # Structural references are reproducible from hash-bound inputs. Keep the
    # acquisition scores and KB history, not a second copy of the fingerprints.
    details["parameters"] = {
        key: value for key, value in parameters.items()
        if key not in {"ene_references", "diene_references"}
    }
    return {
        "schema": "tricycle.regression-selection/v1",
        "selected_pair_ids": selected, "selected_path_ids": expected, "details": details,
    }


def collect_round(
    bundle: Path, task: dict, result: Path, exit_code: int, *, pool_csv: Path | None = None,
) -> None:
    """Publish four files; an explicit relocated pool must match its recorded hash."""
    root = (bundle / task["round_output"]).resolve()
    if not root.is_relative_to(bundle.resolve()):
        raise ValueError("Round output escapes its bundle")
    result.mkdir(parents=True, exist_ok=True)
    if any((result / name).exists() for name in (
        "run.json", "selection.json", "predictions.csv", "status.csv", "records.sqlite", "checkpoints.csv",
    )):
        raise ValueError("Use a new result directory; published regression results are immutable")
    for key in ("retain_checkpoint", "retain_diagnostics"):
        if type(task.get(key, False)) is not bool:
            raise ValueError(f"{key} must be a boolean")
    record_path = root / "run.json"
    record: dict = {}
    error: Exception | None = None
    try:
        if record_path.is_file():
            record = json.loads(record_path.read_text())
        if exit_code == 0 and task.get("round_output_kind") == "trajectory":
            if record.get("status") != "completed" or record.get("schema") != "tricycle.regression-trajectory/v1":
                raise ValueError("Trajectory did not complete")
            if set(record["output_sha256"]) != {"records.sqlite", "checkpoints.csv"}:
                raise ValueError("Trajectory output manifest differs")
            for name, value in record["output_sha256"].items():
                if (root / name).is_symlink() or _digest(root / name) != value:
                    raise ValueError("Trajectory output hash mismatch")
            from tricycle_core.record_ledger import RecordLedger
            RecordLedger(root / "records.sqlite").verify()
            for name in record["output_sha256"]:
                shutil.copyfile(root / name, result / name)
        elif exit_code == 0:
            selected = _validate(root, record, pool_csv)
            if task.get("retain_checkpoint", False):
                name = "model.pt" if task["model"] in {"bee", "chemprop_cgr_ensemble"} else "model.joblib"
                if name not in record["output_sha256"]:
                    raise ValueError("Requested checkpoint missing from regression outputs")
                shutil.copyfile(root / name, result / name)
            shutil.copyfile(root / "predictions.csv", result / "predictions.csv")
            _json(result / "selection.json", selected)
    except Exception as exc:
        error = exc
        exit_code = exit_code or 1

    failure, next_action, retries = "", "", 0
    for state_path in result.glob("*-state.toml"):
        state = tomllib.loads(state_path.read_text())
        retries += sum(item["attempt"] > 1 for item in state.get("initialization_attempts", []))
        if state.get("status") == "failed":
            failure = state.get("failure_reason", "initialization_failed")
            next_action = state.get("next_action", "inspect_error")
    if error is not None:
        failure, next_action = "result_validation_failed", "inspect_error"
    with (result / "status.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "model", "fold", "status", "exit_code", "initialization_retries",
            "failure_reason", "next_action",
        ])
        writer.writeheader()
        writer.writerow({
            "model": task["model"], "fold": task["fold"],
            "status": "complete" if exit_code == 0 else "failed",
            "exit_code": exit_code, "initialization_retries": retries,
            "failure_reason": failure or ("execution_failed" if exit_code else ""),
            "next_action": next_action or ("inspect_error" if exit_code else ""),
        })
    retain_diagnostics = bool(exit_code) or task.get("retain_diagnostics", False)
    # These are the current worker's generated diagnostics, not historical runs.
    diagnostics = list(result.glob("*-state.toml")) + list(result.glob("*-install.log"))
    diagnostics += list(result.glob("*-pip-*.txt")) + list(result.glob("*-environment-smoke.toml"))
    if (result / "stages").exists():
        diagnostics.append(result / "stages")
    for path in diagnostics:
        if retain_diagnostics:
            target = result / "diagnostics" / path.name
            target.parent.mkdir(exist_ok=True)
            shutil.move(str(path), target)
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    if retain_diagnostics:
        target = result / "diagnostics/round"
        target.mkdir(parents=True, exist_ok=True)
        names: tuple[str, ...] = ("run.json", "selection.json", "sampling-input.json", "selected-paths.json")
        if task.get("round_output_kind") == "trajectory":
            names = ("run.json", "records.sqlite", "checkpoints.csv")
        if exit_code:
            names += ("predictions.csv",)
        for name in names:
            source = root / name
            if source.is_file() and not source.is_symlink():
                shutil.copyfile(source, target / name)
        if error is not None:
            _json(result / "diagnostics/collection-error.json", {"error": f"{type(error).__name__}: {error}"})
    published = {key: value for key, value in record.items()
                 if key not in {"selected_pair_ids", "selected_path_ids", "output_sha256", "schema"}}
    published.update({
        "schema": ("tricycle.regression-trajectory/v1" if task.get("round_output_kind") == "trajectory"
                   else "tricycle.regression-combination-result/v1"),
        "status": "completed" if exit_code == 0 else "failed",
        "execution_binding": {key: task[key] for key in
                              ("model", "environment_model", "accelerator", "source_sha256")
                              if key in task},
        "retention": {"checkpoint": task.get("retain_checkpoint", False), "diagnostics": retain_diagnostics},
        "output_sha256": {
            path.relative_to(result).as_posix(): _digest(path)
            for path in sorted(result.rglob("*")) if path.is_file()
        },
    })
    if record_path.is_file():
        published["source_record_sha256"] = _digest(record_path)
    if error is not None:
        published["error"] = f"{type(error).__name__}: {error}"
    _json(result / "run.json", published)
    if error is not None:
        raise error
