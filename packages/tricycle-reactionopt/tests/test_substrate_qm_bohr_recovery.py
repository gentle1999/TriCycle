"""Recovery must reuse accepted Gaussian work and reject altered evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from tricycle_reactionopt.substrate_qm_bohr_recovery import _source_task

GAUSSIAN_LOG = """ Standard orientation:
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


def _task() -> dict:
    return {
        "index": 1, "conformer": 0, "name": "water", "charge": 0,
        "multiplicity": 1,
        "coordinates": [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.75, 0.58],
                        ["H", 0.0, -0.75, 0.58]],
        "sampling_sha256": "a" * 64,
    }


def test_accepted_gaussian_becomes_orca_only(tmp_path: Path) -> None:
    task = _task()
    result = tmp_path / task["name"]
    result.mkdir()
    log = GAUSSIAN_LOG.encode()
    (result / "water.log").write_bytes(log)
    (result / "status.json").write_text(json.dumps({
        "index": 1, "conformer": 0, "name": "water",
        "sampling_sha256": "a" * 64,
        "gaussian": "accepted", "orca": "rejected", "complete": True,
        "gaussian_log_sha256": hashlib.sha256(log).hexdigest(),
        "minimum_frequency_cm-1": 100.0,
    }))
    state, detail = _source_task(task, tmp_path, "21100851")
    assert state == "orca_only"
    assert detail["minimum_frequency_cm-1"] == 100.0
    assert detail["source_job_id"] == "21100851"
    assert len(detail["optimized_coordinates"]) == 3


def test_accepted_gaussian_with_changed_log_is_rejected(tmp_path: Path) -> None:
    task = _task()
    result = tmp_path / task["name"]
    result.mkdir()
    (result / "water.log").write_text(GAUSSIAN_LOG)
    (result / "status.json").write_text(json.dumps({
        "index": 1, "conformer": 0, "name": "water",
        "sampling_sha256": "a" * 64,
        "gaussian": "accepted", "gaussian_log_sha256": "0" * 64,
    }))
    with pytest.raises(ValueError, match="hash differs"):
        _source_task(task, tmp_path, "21100851")


def test_interrupted_gaussian_remains_fresh(tmp_path: Path) -> None:
    task = _task()
    result = tmp_path / task["name"]
    result.mkdir()
    (result / "water.log").write_text("Gaussian calculation interrupted\n")
    (result / "status.json").write_text(json.dumps({
        "index": 1, "conformer": 0, "name": "water",
        "sampling_sha256": "a" * 64,
        "gaussian": "pending", "complete": False,
    }))
    state, _ = _source_task(task, tmp_path, "21100851")
    assert state == "fresh"
