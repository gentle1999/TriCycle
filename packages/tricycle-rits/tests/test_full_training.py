"""Map-order and generated-corpus checks without a training dependency."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from tricycle_rits.full_training import _check_native_bonds, _molecules, verify_inference


class TensorView:
    def __init__(self, values: list[list[int]], *, columns: bool = False) -> None:
        self.values = values
        self.shape = (2, len(values)) if columns else (len(values), 2)
        self.T = self

    def tolist(self) -> list[list[int]]:
        return self.values


def test_bond_validation_uses_maps_instead_of_smiles_positions() -> None:
    pytest.importorskip("rdkit")
    # Parsing order [2, 3, 1] is a non-self-inverse permutation.
    molecules = _molecules("[H:2][C:3]#[N:1]>>[N:1]#[C:3][H:2]")
    data = SimpleNamespace(
        edge_index=TensorView([[1, 2], [2, 1], [2, 0], [0, 2]], columns=True),
        edge_attr=TensorView([[1, 1], [1, 1], [3, 3], [3, 3]]),
    )
    _check_native_bonds(data, molecules)
    data.edge_attr.values[2][0] = 0
    with pytest.raises(ValueError, match="bond tensors disagree"):
        _check_native_bonds(data, molecules)


def test_inference_check_rejects_missing_nonfinite_and_misordered_outputs(tmp_path: Path) -> None:
    pytest.importorskip("rdkit")
    reactions, xyz, report = (tmp_path / name for name in ("inputs.smi", "out.xyz", "report.json"))
    reactions.write_text("[H:2][C:3]#[N:1]>>[N:1]#[C:3][H:2]\n")
    xyz.write_text("3\ngenerated\nN 0 0 0\nH 1 1 1\nC 2 2 2\n")
    assert verify_inference(reactions=reactions, xyz=xyz, report=report)["structures"] == 1
    xyz.write_text("3\ngenerated\nH 0 0 0\nN 1 1 1\nC 2 2 2\n")
    with pytest.raises(ValueError, match="elements or order"):
        verify_inference(reactions=reactions, xyz=xyz, report=report)
    xyz.write_text("3\ngenerated\nN nan 0 0\nH 1 1 1\nC 2 2 2\n")
    with pytest.raises(ValueError, match="non-finite"):
        verify_inference(reactions=reactions, xyz=xyz, report=report)
    xyz.write_text("")
    with pytest.raises(ValueError, match="found 0"):
        verify_inference(reactions=reactions, xyz=xyz, report=report)


def test_dpa_bond_validation_keeps_stereo_edges_but_rejects_missing_chemical_bonds() -> None:
    pytest.importorskip("rdkit")
    molecules = _molecules("[H:2][C:3]#[N:1]>>[N:1]#[C:3][H:2]")
    data = SimpleNamespace(
        edge_index=TensorView([[1, 2], [2, 1], [2, 0], [0, 2], [0, 1]], columns=True),
        edge_attr=TensorView([[1, 1], [1, 1], [3, 3], [3, 3], [5, 0]]),
    )
    _check_native_bonds(data, molecules, kekulize=True, add_stereo=True)
    with pytest.raises(ValueError, match="edge encoding"):
        _check_native_bonds(data, molecules, add_stereo=False)
    data.edge_attr.values[2] = [7, 7]
    with pytest.raises(ValueError, match="bond tensors disagree"):
        _check_native_bonds(data, molecules, kekulize=True, add_stereo=True)
