from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from tricycle_agent.cli import main


def test_screening_cli_plans_without_input_and_runs_local_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("rdkit")
    source = tmp_path / "source"
    request = tmp_path / "request.toml"
    request.write_text(f'source_dir = "{source}"\ninput_glob = "*.smi"\n')
    assert main(["plan", "reactionopt.screen-substrates", str(request)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["metadata"]["source_accessed"] is False
    assert not source.exists()
    source.mkdir()
    (source / "molecules.smi").write_text("smiles zinc_id\nC=CCC 01\nC=CCCC 02\n")
    run = tmp_path / "run"
    assert (
        main(
            [
                "run",
                "reactionopt.screen-substrates",
                str(request),
                "--run-dir",
                str(run),
                "--run-id",
                "local-screen",
                "--live",
            ]
        )
        == 0
    )
    summary = tomllib.loads((run / "screening/summary.toml").read_text())
    assert summary["complete"] is True
    assert summary["counts"]["ene"]["accepted"] == 1
    state = tomllib.loads((run / "run.toml").read_text())
    assert state["run"]["status"] == "succeeded"
