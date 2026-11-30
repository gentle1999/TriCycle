"""Bohr worker tests for the frozen Gaussian frequency gate and ORCA handoff."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tricycle_reactionopt import substrate_qm as protocol
from tricycle_reactionopt import substrate_qm_bohr as bohr


def test_partition_runs_orca_only_after_positive_frequencies(
    tmp_path: Path, monkeypatch,
) -> None:
    worker = tmp_path / "worker-000"
    (worker / "tasks").mkdir(parents=True)
    (worker / "common").mkdir()
    spec = worker / "tasks" / "partition.toml"
    spec.write_text('name = "partition-000"\npartition_file = "partition.json"\ntask_count = 2\n')
    coordinates = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.75, 0.58],
                   ["H", 0.0, -0.75, 0.58]]
    (worker / "common" / "partition.json").write_text(json.dumps({
        "schema_version": "substrate-qm-bohr-partition-v1",
        "gaussian_route": protocol.GAUSSIAN_ROUTE,
        "orca_route": protocol.ORCA_ROUTE,
        "substrate_qm_sha256": protocol._sha256(Path(protocol.__file__)),
        "tasks": [
            {"index": number, "conformer": 0, "name": name, "charge": 0,
             "multiplicity": 1, "coordinates": coordinates,
             "sampling_sha256": "a" * 64}
            for number, name in enumerate(("good", "bad"))
        ],
    }))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gaussian = bin_dir / "g16"
    gaussian.write_text("""#!/bin/sh
cat >/dev/null
case "$GAUSS_SCRDIR" in *bad*) freq='-20.0 200.0 300.0';; *) freq='100.0 200.0 300.0';; esac
cat <<EOF
 Standard orientation:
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
 Frequencies -- $freq
 Normal termination of Gaussian 16
EOF
""")
    gaussian.chmod(0o755)
    orca = bin_dir / "orca"
    marker = tmp_path / "orca-calls.txt"
    orca.write_text("#!/bin/sh\nprintf 'called\\n' >> \"$ORCA_MARKER\"\n"
                    "printf 'FINAL SINGLE POINT ENERGY -76.12\\nORCA TERMINATED NORMALLY\\n'\n")
    orca.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("ORCA_MARKER", str(marker))
    summary = bohr.run_partition(spec, worker / "results")
    assert summary["completed"] == 2
    assert summary["gaussian_accepted"] == 1
    assert summary["gaussian_rejected"] == 1
    assert summary["orca_accepted"] == 1
    assert marker.read_text() == "called\n"
    assert json.loads((worker / "results" / "good" / "status.json").read_text())[
        "orca_energy_hartree"
    ] == -76.12
    assert not (worker / "results" / "bad" / "bad.inp").exists()


def test_reused_gaussian_skips_g16_and_runs_orca(tmp_path: Path, monkeypatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    g16_marker = tmp_path / "g16-called"
    g16 = bin_dir / "g16"
    g16.write_text(f"#!/bin/sh\ntouch '{g16_marker}'\n")
    g16.chmod(0o755)
    orca = bin_dir / "orca"
    orca.write_text("#!/bin/sh\nprintf 'FINAL SINGLE POINT ENERGY -76.12\\nORCA TERMINATED NORMALLY\\n'\n")
    orca.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    coordinates = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.75, 0.58],
                   ["H", 0.0, -0.75, 0.58]]
    payload = {
        "index": 1, "conformer": 0, "name": "reuse", "charge": 0,
        "multiplicity": 1, "coordinates": coordinates,
        "sampling_sha256": "a" * 64,
        "gaussian_reuse": {
            "optimized_coordinates": coordinates,
            "minimum_frequency_cm-1": 100.0,
            "gaussian_log_sha256": "b" * 64,
            "source_job_id": "21100851",
        },
    }
    status = bohr.run_reused_gaussian_task(payload, tmp_path / "results")
    assert status["gaussian"] == "accepted"
    assert status["gaussian_reused"] is True
    assert status["orca"] == "accepted"
    assert status["orca_energy_hartree"] == -76.12
    assert not g16_marker.exists()
