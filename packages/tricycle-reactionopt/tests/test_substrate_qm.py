"""Acceptance tests for the Gaussian-to-ORCA handoff."""

import csv
import json

import pytest
from tricycle_reactionopt.substrate_qm import (
    gaussian_input,
    orca_input,
    prepare,
    validate_gaussian,
    validate_orca,
)


def test_prepare_uses_frozen_role_boundary_for_smoke(tmp_path) -> None:
    sources = {}
    for role, count in (("ene", 2), ("diene", 3)):
        source = tmp_path / f"input-{role}.csv"
        with source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["role", "isomeric_smiles", "zinc_id"])
            writer.writeheader()
            writer.writerows({"role": role, "isomeric_smiles": "C=C", "zinc_id": str(i)}
                             for i in range(count))
        sources[role] = source
    run = tmp_path / "run"
    prepare(run, sources["ene"], sources["diene"])
    request = json.loads((run / "request.json").read_text())
    assert request["substrate_count"] == 5
    assert request["smoke_indices"] == [0, 2]


def _gaussian_log(frequencies: str) -> str:
    return f""" Standard orientation:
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
 Frequencies -- {frequencies}
 Normal termination of Gaussian 16
"""


def test_frequency_gate_accepts_complete_positive_spectrum() -> None:
    values, geometry = validate_gaussian(_gaussian_log("100.0 200.0 300.0"), 3)
    assert values == [100.0, 200.0, 300.0]
    assert len(geometry) == 3
    assert geometry[0][0] == "O"


@pytest.mark.parametrize("frequencies", ["-1.0 200.0 300.0", "0.0 200.0 300.0",
                                          "100.0 200.0"])
def test_frequency_gate_rejects_nonminima_and_partial_spectra(frequencies: str) -> None:
    with pytest.raises(ValueError):
        validate_gaussian(_gaussian_log(frequencies), 3)


def test_orca_requires_normal_end_and_energy() -> None:
    assert validate_orca("FINAL SINGLE POINT ENERGY -76.12\nORCA TERMINATED NORMALLY") == -76.12
    with pytest.raises(ValueError):
        validate_orca("FINAL SINGLE POINT ENERGY -76.12")


def test_input_methods_match_approved_templates() -> None:
    coordinates = [("H", 0.0, 0.0, 0.0)]
    gaussian = gaussian_input("sample-c00", 0, 2, coordinates)
    orca = orca_input(0, 2, coordinates)
    assert "#p b3lyp/def2svp opt freq em=gd3bj" in gaussian
    assert "%nprocshared=16" in gaussian
    assert "wB97M-V def2-TZVPP RIJCOSX def2/J TightSCF DefGrid3 NoAutoStart SP" in orca
    assert "%maxcore 4000" in orca
