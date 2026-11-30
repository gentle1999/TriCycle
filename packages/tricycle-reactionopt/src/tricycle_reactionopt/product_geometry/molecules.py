"""Conformer iteration, ASE conversion, and fixed-order RMSD."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from rdkit import Chem


def get_mol_valid_confs(
    mol: Chem.Mol, valid_conf_ids: Sequence[int] | None = None
) -> Generator[Chem.Mol, Any, None]:
    if valid_conf_ids is None:
        for conf in mol.GetConformers():
            new_mol = Chem.Mol(mol)
            new_mol.RemoveAllConformers()
            new_mol.AddConformer(Chem.Conformer(conf), assignId=True)
            yield new_mol
    else:
        for conf_id in valid_conf_ids:
            new_mol = Chem.Mol(mol)
            new_mol.RemoveAllConformers()
            new_mol.AddConformer(Chem.Conformer(mol.GetConformer(conf_id)), assignId=True)
            yield new_mol


def rdkit_to_ase(mol: Chem.Mol, conf_idx: int = 0) -> Atoms:
    assert mol.GetNumConformers() > 0, "Molecule must have conformers."
    assert mol.GetConformer(conf_idx) is not None, f"Conformer {conf_idx} does not exist."
    atom_symbols = [mol.GetAtomWithIdx(idx).GetSymbol() for idx in range(mol.GetNumAtoms())]
    atom_positions = mol.GetConformer(conf_idx).GetPositions()
    return Atoms(atom_symbols, positions=atom_positions)


def fixed_atom_order_coordinate_rms(
    probe_positions: np.ndarray,
    reference_positions: np.ndarray,
    *,
    atom_indices: Sequence[int] | None = None,
) -> float:
    """Return Kabsch-aligned RMSD without atom reordering."""
    probe = np.asarray(probe_positions, dtype=float)
    reference = np.asarray(reference_positions, dtype=float)
    if atom_indices is not None:
        probe = probe[list(atom_indices)]
        reference = reference[list(atom_indices)]
    if probe.shape != reference.shape:
        raise ValueError("probe_positions and reference_positions must have the same shape.")
    if probe.size == 0:
        return 0.0
    probe_centered = probe - probe.mean(axis=0)
    reference_centered = reference - reference.mean(axis=0)
    u_matrix, _singular_values, vt_matrix = np.linalg.svd(probe_centered.T @ reference_centered)
    rotation = u_matrix @ vt_matrix
    if np.linalg.det(rotation) < 0.0:
        u_matrix[:, -1] *= -1.0
        rotation = u_matrix @ vt_matrix
    diff = probe_centered @ rotation - reference_centered
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
