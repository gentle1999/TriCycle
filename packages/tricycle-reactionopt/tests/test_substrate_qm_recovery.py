"""Checks for the geometry rescue boundary before remote smoke execution."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from tricycle_reactionopt import substrate_qm_recovery as recovery
from tricycle_reactionopt.substrate_qm_recovery import _mode_geometry, _same_geometry


def test_imaginary_mode_generates_symmetric_distinct_guesses() -> None:
    log = """ Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.000000
      2          1           0        0.000000    0.750000    0.580000
      3          1           0        0.000000   -0.750000    0.580000
 ---------------------------------------------------------------------
 Frequencies --    -50.0000               100.0000               200.0000
 Red. masses --      1.0000                 1.0000                 1.0000
 Frc consts  --      1.0000                 1.0000                 1.0000
 IR Inten    --      1.0000                 1.0000                 1.0000
  Atom  AN      X      Y      Z        X      Y      Z        X      Y      Z
     1   8     0.00   0.20   0.00     0.00   0.00  -0.10     0.00  -0.10   0.00
     2   1     0.00  -0.40   0.00     0.00   0.00   0.20     0.00   0.20   0.00
     3   1     0.00  -0.40   0.00     0.00   0.00   0.20     0.00   0.20   0.00
"""
    plus, minus = _mode_geometry(log, 3, 0.1)
    original = np.array([[0.0, 0.0, 0.0], [0.0, 0.75, 0.58], [0.0, -0.75, 0.58]])
    first = np.array([atom[1:] for atom in plus])
    second = np.array([atom[1:] for atom in minus])
    assert np.allclose((first + second) / 2, original)
    assert np.max(np.linalg.norm(first - original, axis=1)) == pytest.approx(0.1)
    assert plus != minus


def test_saddle_deduplication_ignores_global_rotation_and_translation() -> None:
    left = [("O", 0.0, 0.0, 0.0), ("H", 0.0, 1.0, 0.0), ("H", 0.5, 0.0, 0.0)]
    right = [("O", 3.0, 4.0, 2.0), ("H", 2.0, 4.0, 2.0), ("H", 3.0, 4.5, 2.0)]
    assert _same_geometry(left, right)
    assert not _same_geometry(left, [left[0], left[2], left[1]])


def test_batch_gate_requires_finished_smokes_and_skips_failed_category(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    categories = ["embedding_failure", "all_imaginary_frequency",
                  "gaussian_optimization_failure"]
    request = {
        "cases": [{"index": index, "identity": f"case-{index}", "category": category}
                  for index, category in enumerate(categories)],
        "smoke_indices": {category: index for index, category in enumerate(categories)},
    }
    monkeypatch.setattr(recovery, "_request", lambda _path: request)
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(stdout="job.tc6000\n")

    monkeypatch.setattr(recovery.subprocess, "run", fake_run)
    for index in (0, 1):
        path = tmp_path / "results" / f"case-{index}" / "status.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"complete": True, "success": index == 1}))
    with pytest.raises(ValueError, match="not all recovery smoke jobs"):
        recovery.submit_batch(tmp_path)
    assert not commands
    path = tmp_path / "results" / "case-2" / "status.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"complete": True, "success": True}))
    receipt = recovery.submit_batch(tmp_path)
    assert [item["category"] for item in receipt["submissions"]] == categories[1:]
    assert len(commands) == 2
    assert receipt["categories"]["embedding_failure"]["outcome"] == "failed"
