"""Scheduling limits must reach the shared stage runner without changing fits."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from tricycle_core.toml import dump_toml

from tricycle_sar.backends.execution import execute


@pytest.mark.parametrize("limit,expected,threads", [(None, 7200, 1), (21600, 21600, 16)])
def test_training_stage_receives_explicit_or_existing_timeout(
    tmp_path: Path, limit: int | None, expected: int, threads: int,
) -> None:
    common = tmp_path / "common"
    (common / "classical_bundle").mkdir(parents=True)
    directory = tmp_path / ".sar-model-environment/classical"
    (directory / "env/bin").mkdir(parents=True)
    (directory / "env/bin/python").touch()
    (directory.parent / "ready").touch()
    (directory / "runtime.json").write_text("{}")
    dump_toml(directory / "state.toml", {"model": "classical", "status": "environment-installed"})
    task = {"model": "fingerprint_rf", "environment_model": "classical", "fold": 0,
            "bundle_name": "classical_bundle", "cpu_threads": threads}
    if limit is not None:
        task["training_timeout_seconds"] = limit
    path = tmp_path / "task.toml"
    dump_toml(path, task)
    with patch("tricycle_sar.backends.execution.subprocess.run",
               return_value=SimpleNamespace(stdout=json.dumps({"directory": str(directory)}))) as runner:
        execute(path, common, tmp_path / "results")
    stages = [c.args[0] for c in runner.call_args_list if "--timeout" in c.args[0]]
    assert len(stages) == 1
    assert stages[0][stages[0].index("--timeout") + 1] == str(expected)
    training_call = next(c for c in runner.call_args_list if "--timeout" in c.args[0])
    assert training_call.kwargs["env"]["OMP_NUM_THREADS"] == str(threads)
    assert training_call.kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1"


@pytest.mark.parametrize("field", ["training_timeout_seconds", "cpu_threads",
                                   "initialization_budget_seconds", "venv_timeout_seconds"])
@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_stage_limit_fails_before_external_execution(
    tmp_path: Path, limit: object, field: str,
) -> None:
    path = tmp_path / "task.toml"
    dump_toml(path, {"model": "fingerprint_rf", "fold": 0, "bundle_name": "classical_bundle",
                     field: limit})
    with (
        patch("tricycle_sar.backends.execution.subprocess.run") as runner,
        pytest.raises(ValueError, match=field),
    ):
        execute(path, tmp_path / "common", tmp_path / "results")
    runner.assert_not_called()


@pytest.mark.parametrize("overrides,budget,venv", [({}, 1800, 900),
    ({"initialization_budget_seconds": 5400, "venv_timeout_seconds": 3600}, 5400, 3600)])
def test_initializer_and_outer_watchdog_use_consistent_limits(
    tmp_path: Path, overrides: dict, budget: int, venv: int,
) -> None:
    common = tmp_path / "common"
    (common / "classical_bundle").mkdir(parents=True)
    directory = tmp_path / ".sar-model-environment/classical"
    directory.mkdir(parents=True)
    (directory / "runtime.json").write_text("{}")
    dump_toml(directory / "state.toml", {"model": "classical", "status": "environment-installed"})
    task = {"model": "fingerprint_rf", "fold": 0, "bundle_name": "classical_bundle", **overrides}
    path = tmp_path / "task.toml"
    dump_toml(path, task)
    with patch("tricycle_sar.backends.execution.subprocess.run",
               return_value=SimpleNamespace(stdout=json.dumps({"directory": str(directory)}))) as runner:
        execute(path, common, tmp_path / "results", initialize_only=True)
    argv = runner.call_args_list[0].args[0]
    assert argv[argv.index("--timeout") + 1] == str(budget + 600)
    if overrides:
        assert argv[argv.index("--initialization-budget-seconds") + 1] == str(budget)
        assert argv[argv.index("--venv-timeout-seconds") + 1] == str(venv)
    assert len(runner.call_args_list) == 2  # Initialization and plan; no training.
