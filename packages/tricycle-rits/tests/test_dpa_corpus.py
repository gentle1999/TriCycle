"""Checks that RitS labels use the final DPA optimization frame."""

from pathlib import Path

import pytest
from tricycle_rits.dpa_corpus import _final_gpu_xyz


def test_final_gpu_xyz_uses_last_frame_and_gaussian_energy(tmp_path: Path) -> None:
    xyz = tmp_path / "route.ts.xyz"
    log = tmp_path / "route.log"
    xyz.write_text(
        "1\nE = -1.0\nH 0.0 0.0 0.0\n"
        "1\nE = -2.0\nH 0.0 0.0 1.0\n"
    )
    log.write_text("archive\\HF=-2.\n 0\\R\n MSD=0.0\\@\nNormal termination of Gaussian 16\n")
    frame, count = _final_gpu_xyz(xyz, log)
    assert count == 2
    assert frame == "1\nE = -2.0\nH 0.0 0.0 1.0\n"


def test_final_gpu_xyz_rejects_incomplete_trajectory(tmp_path: Path) -> None:
    xyz = tmp_path / "route.ts.xyz"
    log = tmp_path / "route.log"
    xyz.write_text("1\nE = -1.0\nH 0.0 0.0 0.0\n1\nE = -2.0\n")
    log.write_text("archive\\HF=-2.0\\RMSD=0.0\\@\n")
    with pytest.raises(ValueError, match="Incomplete DPA XYZ frame"):
        _final_gpu_xyz(xyz, log)
