"""Checks for per-stage PBS work and the Gaussian-to-ORCA gate."""

import json
import os
from pathlib import Path

import pytest
from rdkit.Chem import AllChem
from tricycle_reactionopt import substrate_qm_staged as staged


def _row() -> dict[str, str]:
    return {"role": "ene", "isomeric_smiles": "O", "zinc_id": "",
            "fixed_substrate_id": "0"}


def _request(original: Path) -> dict:
    return {"indices": [0], "original_dir": str(original),
            "sampling": {"target_conformers": 10},
            "gaussian_route": "#p b3lyp/def2svp opt freq em=gd3bj",
            "orca_route": staged.orca_input(0, 1, [("O", 0, 0, 0)]).splitlines()[0]}


def test_one_sampling_job_dispatches_only_existing_conformers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = tmp_path / "original"
    run = tmp_path / "staged"
    run.mkdir()
    request = _request(original)
    monkeypatch.setattr(staged, "_request", lambda _run: request)
    monkeypatch.setattr(staged, "_rows", lambda _run: [_row()])

    def two_conformers(mol, _config, *, side):
        assert side == "ene"
        assert AllChem.EmbedMultipleConfs(mol, numConfs=2, randomSeed=3407)
        return mol

    monkeypatch.setattr(staged, "sample_conformer_ensemble", two_conformers)
    staged.sample(run, 0)
    destination = run / "results" / "00000-ene-fixed-0"
    sampling = json.loads((destination / "sampling.json").read_text())
    assert sampling["complete"]
    assert len(sampling["conformers"]) == 2
    assert not list(destination.glob("*.gjf"))
    assert not list(destination.glob("*.inp"))

    calls = []

    def submit(command, _run):
        calls.append(command)
        return f"{len(calls)}[].tc6000"

    monkeypatch.setattr(staged, "_submit", submit)
    receipt = staged.advance_gaussian(run)
    assert receipt["task_count"] == 2
    assert len(receipt["chunks"]) == 1
    assert calls[0][calls[0].index("-t") + 1] == "0-1"
    assert calls[1][calls[1].index("-W") + 1] == "depend=afteranyarray:1[].tc6000"
    assert staged.advance_gaussian(run) == receipt
    assert len(calls) == 2

    first, second = sampling["conformers"]
    (destination / f"{first['name']}.gaussian.json").write_text(json.dumps({
        "complete": True, "outcome": "accepted",
    }))
    (destination / f"{second['name']}.gaussian.json").write_text(json.dumps({
        "complete": True, "outcome": "rejected",
    }))
    orca_receipt = staged.advance_orca(run, 0)
    assert orca_receipt["accepted_count"] == 1
    assert orca_receipt["rejected_count"] == 1
    assert calls[2][calls[2].index("-t") + 1] == "0-0"
    assert json.loads((run / "tasks" / "orca-000.json").read_text()) == [
        {"index": 0, "conformer": 0}
    ]


def test_large_campaign_keeps_bulk_submission_and_explicit_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "staged"
    run.mkdir()
    monkeypatch.setattr(staged, "_request", lambda _run: {
        "indices": list(range(201)),
    })
    monkeypatch.setattr(staged, "_destination", lambda _run, _request, index: (
        run / "results" / str(index)
    ))
    for index in range(201):
        destination = run / "results" / str(index)
        destination.mkdir(parents=True)
        (destination / "sampling.json").write_text(json.dumps({
            "complete": True, "conformers": [{} for _ in range(10)],
        }))
    calls = []

    def submit(command, _run):
        calls.append(command)
        return f"{len(calls)}[].tc6000"

    monkeypatch.setattr(staged, "_submit", submit)
    plan = staged.advance_gaussian(run, submit=False)
    assert plan["task_count"] == 2010
    assert [chunk["task_count"] for chunk in plan["chunks"]] == [2000, 10]
    assert plan["submission"] == "deferred_to_wave_controller"
    assert not (run / "gaussian-submission.json").exists()
    assert staged.advance_gaussian(run, submit=False) == plan
    assert not calls
    receipt = staged.advance_gaussian(run)
    assert receipt["task_count"] == 2010
    assert [chunk["task_count"] for chunk in receipt["chunks"]] == [2000, 10]
    assert len(calls) == 4
    assert staged.advance_gaussian(run) == receipt
    assert len(calls) == 4


def test_generated_scripts_keep_stages_single_node_and_submit_from_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = tmp_path / "original"
    original.mkdir()
    (original / "request.json").write_text("{}")
    run = tmp_path / "staged"
    monkeypatch.setattr(staged, "_verify_original", lambda _run: {
        "sampling": staged.ConformerSamplingConfig().to_dict(),
        "gaussian_route": staged.gaussian_input("x", 0, 1, [("O", 0, 0, 0)]).splitlines()[3],
        "orca_route": staged.orca_input(0, 1, [("O", 0, 0, 0)]).splitlines()[0],
        "acceptance": "positive frequencies",
    })
    monkeypatch.setattr(staged, "_rows", lambda _run: [_row()])
    staged.prepare(run, original, [0])
    assert "nodes=1:ppn=1" in (run / "sample.pbs").read_text()
    gaussian_script = (run / "gaussian.pbs").read_text()
    orca_script = (run / "orca.pbs").read_text()
    assert "nodes=1:ppn=16" in gaussian_script
    assert "nodes=1:ppn=16" in orca_script
    assert gaussian_script.index('source "$HOME/g16-c01avx2-env.sh"') < gaussian_script.index(
        "set -eo pipefail"
    )
    assert orca_script.index("module load orca/6.1.1") < orca_script.index("set -eo pipefail")
    assert "ssh -o BatchMode=yes" in (run / "gaussian-gate.pbs").read_text()
    assert '"$CHUNK"' in (run / "orca-gate.pbs").read_text()
    assert "%" not in (run / "sample.pbs").read_text()

    calls = []
    monkeypatch.setattr(staged, "_request", lambda _run: {"indices": [0]})
    monkeypatch.setattr(staged, "_submit", lambda command, _run: (
        calls.append(command) or f"{len(calls)}[].tc6000"
    ))
    receipt = staged.submit_samples(run)
    assert receipt["sample_array"] == "1[].tc6000"
    assert calls[1][calls[1].index("-W") + 1] == "depend=afteranyarray:1[].tc6000"
    assert staged.submit_samples(run) == receipt
    assert len(calls) == 2


def test_orca_worker_refuses_unaccepted_gaussian(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = tmp_path / "original"
    run = tmp_path / "staged"
    destination = run / "results" / "00000-ene-fixed-0"
    destination.mkdir(parents=True)
    (run / "tasks").mkdir()
    (run / "tasks" / "orca-000.json").write_text('[{"index": 0, "conformer": 0}]')
    (destination / "sampling.json").write_text(json.dumps({
        "conformers": [{"name": "00000-ene-fixed-0-c00"}],
    }))
    (destination / "00000-ene-fixed-0-c00.gaussian.json").write_text(json.dumps({
        "complete": True, "outcome": "rejected",
    }))
    monkeypatch.setattr(staged, "_request", lambda _run: _request(original))
    monkeypatch.setattr(staged, "_rows", lambda _run: [_row()])
    with pytest.raises(ValueError, match="frequency gate"):
        staged.orca(run, 0, 0)
    assert not list(destination.glob("*.inp"))


def test_gaussian_and_orca_are_separate_single_calculations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "staged"
    original = tmp_path / "original"
    destination = run / "results" / "00000-ene-fixed-0"
    destination.mkdir(parents=True)
    (run / "tasks").mkdir()
    task = '[{"index": 0, "conformer": 0}]'
    (run / "tasks" / "gaussian-000.json").write_text(task)
    (run / "tasks" / "orca-000.json").write_text(task)
    name = "00000-ene-fixed-0-c00"
    (destination / "sampling.json").write_text(json.dumps({
        "complete": True, "charge": 0, "multiplicity": 1,
        "conformers": [{"name": name, "coordinates": [
            ["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.75, 0.58],
            ["H", 0.0, -0.75, 0.58],
        ]}],
    }))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "calls.txt"
    gaussian_log = """ Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.000000
      2          1           0        0.000000    0.750000    0.580000
      3          1           0        0.000000   -0.750000    0.580000
 ---------------------------------------------------------------------
 Optimization completed.
 Harmonic frequencies (cm**-1)
 Frequencies -- 100.0 200.0 300.0
 Normal termination of Gaussian 16
"""
    g16 = bin_dir / "g16"
    g16.write_text(
        "#!/bin/sh\ncat >/dev/null\nprintf 'g16\\n' >> \"$STAGE_MARKER\"\n"
        "cat <<'EOF'\n" + gaussian_log + "EOF\n"
    )
    g16.chmod(0o755)
    orca = bin_dir / "orca"
    orca.write_text(
        "#!/bin/sh\nprintf 'orca\\n' >> \"$STAGE_MARKER\"\n"
        "printf 'FINAL SINGLE POINT ENERGY -76.12\\nORCA TERMINATED NORMALLY\\n'\n"
    )
    orca.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("STAGE_MARKER", str(marker))
    monkeypatch.setattr(staged, "_request", lambda _run: _request(original))
    monkeypatch.setattr(staged, "_rows", lambda _run: [_row()])
    staged.gaussian(run, 0, 0)
    assert marker.read_text() == "g16\n"
    assert json.loads((destination / f"{name}.gaussian.json").read_text())[
        "outcome"
    ] == "accepted"
    staged.orca(run, 0, 0)
    assert marker.read_text() == "g16\norca\n"
    assert json.loads((destination / f"{name}.orca.json").read_text())[
        "energy_hartree"
    ] == -76.12
