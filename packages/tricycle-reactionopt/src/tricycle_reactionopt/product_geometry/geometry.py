"""Reaction topology and geometry validity checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from rdkit import Chem

from .contracts import ReactionPathContext
from .settings import ValidForceField


@dataclass(frozen=True)
class FourPlusTwoTopology:
    forming_bonds: tuple[tuple[int, int], tuple[int, int]]
    ring_atoms: tuple[int, int, int, int, int, int]
    diene_atoms: tuple[int, int, int, int]
    dienophile_atoms: tuple[int, int]


def detect_4plus2_topology(context: ReactionPathContext) -> FourPlusTwoTopology:
    reactants = _kekulized_mol(context.reactants)
    products = _kekulized_mol(context.products)
    reactants_bond_matrix = _bond_matrix(reactants)
    products_bond_matrix = _bond_matrix(products)
    forming_bonds = _new_bonds(reactants_bond_matrix, products_bond_matrix)
    if len(forming_bonds) != 2:
        raise ValueError(
            "4+2 cycloaddition detection requires exactly two newly formed sigma bonds."
        )

    reactant_fragment_ids = _fragment_ids(reactants)
    cross_fragment_bonds = [
        bond
        for bond in forming_bonds
        if reactant_fragment_ids[bond[0]] != reactant_fragment_ids[bond[1]]
    ]
    if len(cross_fragment_bonds) != 2:
        raise ValueError("4+2 forming bonds must connect two reactant fragments.")

    by_fragment: dict[int, list[int]] = {}
    for begin, end in cross_fragment_bonds:
        by_fragment.setdefault(reactant_fragment_ids[begin], []).append(begin)
        by_fragment.setdefault(reactant_fragment_ids[end], []).append(end)
    if sorted(len(atoms) for atoms in by_fragment.values()) != [2, 2]:
        raise ValueError("4+2 forming bonds must use two atoms from each reactant fragment.")

    fragment_pairs = list(by_fragment.items())
    first_fragment_atoms = tuple(fragment_pairs[0][1])
    second_fragment_atoms = tuple(fragment_pairs[1][1])
    first_paths = _candidate_reactant_paths(
        reactants, first_fragment_atoms[0], first_fragment_atoms[1]
    )
    second_paths = _candidate_reactant_paths(
        reactants,
        second_fragment_atoms[0],
        second_fragment_atoms[1],
    )

    base_candidate_paths = [
        (first_path, second_path) for first_path in first_paths for second_path in second_paths
    ]
    candidate_paths = [
        *base_candidate_paths,
        *((second_path, first_path) for first_path, second_path in base_candidate_paths),
    ]
    for diene_path, dienophile_path in candidate_paths:
        if (
            len(diene_path) == 4
            and len(dienophile_path) == 2
            and _is_conjugated_four_atom_path(reactants, diene_path)
            and _has_multiple_bond(reactants, dienophile_path[0], dienophile_path[1])
        ):
            oriented_paths = _orient_paths_by_forming_bonds(
                cross_fragment_bonds,
                diene_path,
                dienophile_path,
            )
            diene_path, dienophile_path, ordered_bonds = oriented_paths
            return FourPlusTwoTopology(
                forming_bonds=ordered_bonds,
                ring_atoms=_reaction_core_atoms(diene_path, dienophile_path),
                diene_atoms=diene_path,
                dienophile_atoms=dienophile_path,
            )

    raise ValueError("Reaction topology does not match a mapped 4+2 cycloaddition.")


def _copy_conformer_metadata(source: Chem.Conformer, target: Chem.Conformer) -> None:
    for prop_name, value in source.GetPropsAsDict(
        includePrivate=True, includeComputed=True
    ).items():
        if isinstance(value, bool):
            target.SetBoolProp(prop_name, value)
        elif isinstance(value, int):
            target.SetIntProp(prop_name, value)
        elif isinstance(value, float):
            target.SetDoubleProp(prop_name, value)
        else:
            target.SetProp(prop_name, str(value))


def _has_valid_bond_geometry(
    mol: Chem.Mol,
    conf: Chem.Conformer,
    *,
    max_length_ratio: float,
    min_length_ratio: float,
    min_angle_degrees: float,
    min_hydrogen_angle_degrees: float,
    max_angle_degrees: float,
    excluded_bond_pairs: set[tuple[int, int]] | None = None,
) -> bool:
    positions = np.asarray(conf.GetPositions(), dtype=float)
    excluded_pairs = excluded_bond_pairs or set()
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if tuple(sorted((int(begin), int(end)))) in excluded_pairs:
            continue
        distance = float(np.linalg.norm(positions[begin] - positions[end]))
        if not np.isfinite(distance):
            return False
        if distance < _min_reasonable_bond_length(bond) * min_length_ratio:
            return False
        if distance > _max_reasonable_bond_length(bond) * max_length_ratio:
            return False
    if min_angle_degrees > 0.0 or max_angle_degrees > 0.0:
        for atom in mol.GetAtoms():
            center = atom.GetIdx()
            neighbors = [neighbor.GetIdx() for neighbor in atom.GetNeighbors()]
            for first_idx, first in enumerate(neighbors):
                for second in neighbors[first_idx + 1 :]:
                    v1 = _unit_vector(positions[first] - positions[center])
                    v2 = _unit_vector(positions[second] - positions[center])
                    if not np.any(v1) or not np.any(v2):
                        return False
                    angle = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))
                    if not np.isfinite(angle) or angle < min_angle_degrees:
                        return False
                    contains_hydrogen = (
                        mol.GetAtomWithIdx(first).GetAtomicNum() == 1
                        or mol.GetAtomWithIdx(second).GetAtomicNum() == 1
                    )
                    if (
                        contains_hydrogen
                        and min_hydrogen_angle_degrees > 0.0
                        and angle < min_hydrogen_angle_degrees
                    ):
                        return False
                    if (
                        len(neighbors) >= 3
                        and max_angle_degrees > 0.0
                        and angle > max_angle_degrees
                    ):
                        return False
    return True


def _max_reasonable_bond_length(bond: Chem.Bond) -> float:
    periodic_table = Chem.GetPeriodicTable()
    begin = bond.GetBeginAtom()
    end = bond.GetEndAtom()
    covalent = periodic_table.GetRcovalent(begin.GetAtomicNum()) + periodic_table.GetRcovalent(
        end.GetAtomicNum()
    )
    order_factor = {
        Chem.BondType.SINGLE: 1.00,
        Chem.BondType.AROMATIC: 0.95,
        Chem.BondType.DOUBLE: 0.90,
        Chem.BondType.TRIPLE: 0.80,
    }.get(bond.GetBondType(), 1.00)
    return float(covalent * order_factor)


def _min_reasonable_bond_length(bond: Chem.Bond) -> float:
    periodic_table = Chem.GetPeriodicTable()
    begin = bond.GetBeginAtom()
    end = bond.GetEndAtom()
    covalent = periodic_table.GetRcovalent(begin.GetAtomicNum()) + periodic_table.GetRcovalent(
        end.GetAtomicNum()
    )
    order_factor = {
        Chem.BondType.SINGLE: 0.75,
        Chem.BondType.AROMATIC: 0.72,
        Chem.BondType.DOUBLE: 0.68,
        Chem.BondType.TRIPLE: 0.62,
    }.get(bond.GetBondType(), 0.75)
    return float(covalent * order_factor)


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-12:
        return np.zeros(3, dtype=float)
    return vector / norm


def _has_nonbonded_clash(
    mol: Chem.Mol,
    conf: Chem.Conformer,
    *,
    excluded_pairs: set[tuple[int, int]],
    min_vdw_ratio: float,
    min_distance: float,
) -> bool:
    positions = np.asarray(conf.GetPositions(), dtype=float)
    for begin in range(mol.GetNumAtoms()):
        begin_radius = _atom_vdw_radius(mol.GetAtomWithIdx(begin))
        for end in range(begin + 1, mol.GetNumAtoms()):
            if (begin, end) in excluded_pairs:
                continue
            distance = float(np.linalg.norm(positions[begin] - positions[end]))
            if distance < min_distance:
                return True
            end_radius = _atom_vdw_radius(mol.GetAtomWithIdx(end))
            if distance / (begin_radius + end_radius) < min_vdw_ratio:
                return True
    return False


def _atom_vdw_radius(atom: Chem.Atom) -> float:
    radius = Chem.GetPeriodicTable().GetRvdw(atom.GetAtomicNum())
    if radius <= 0.0:
        return Chem.GetPeriodicTable().GetRvdw(6)
    return float(radius)


def _rigid_align_positions(
    moving_positions: np.ndarray, target_positions: np.ndarray
) -> np.ndarray:
    if moving_positions.shape != target_positions.shape:
        raise ValueError("Moving and target coordinate arrays must have the same shape.")
    if moving_positions.ndim != 2 or moving_positions.shape[1] != 3:
        raise ValueError("Coordinate arrays must have shape (n_atoms, 3).")
    if moving_positions.shape[0] == 0:
        return moving_positions.copy()

    moving_center = moving_positions.mean(axis=0)
    target_center = target_positions.mean(axis=0)
    moving_centered = moving_positions - moving_center
    target_centered = target_positions - target_center
    covariance = moving_centered.T @ target_centered
    left, _, right_t = np.linalg.svd(covariance)
    rotation = right_t.T @ left.T
    if np.linalg.det(rotation) < 0.0:
        right_t[-1, :] *= -1.0
        rotation = right_t.T @ left.T
    return moving_centered @ rotation + target_center


def _new_bonds(
    reactants_bond_matrix: np.ndarray,
    products_bond_matrix: np.ndarray,
) -> tuple[tuple[int, int], ...]:
    bonds: list[tuple[int, int]] = []
    atom_count = min(
        reactants_bond_matrix.shape[0],
        reactants_bond_matrix.shape[1],
        products_bond_matrix.shape[0],
        products_bond_matrix.shape[1],
    )
    for begin in range(atom_count):
        for end in range(begin + 1, atom_count):
            if np.isclose(reactants_bond_matrix[begin, end], 0.0) and not np.isclose(
                products_bond_matrix[begin, end],
                0.0,
            ):
                bonds.append((begin, end))
    return tuple(bonds)


def _kekulized_mol(mol: Chem.Mol) -> Chem.Mol:
    kekulized = Chem.Mol(mol)
    try:
        Chem.Kekulize(kekulized, clearAromaticFlags=True)
    except Exception:
        return Chem.Mol(mol)
    return kekulized


def _bond_matrix(mol: Chem.Mol) -> np.ndarray:
    matrix = np.zeros((mol.GetNumAtoms(), mol.GetNumAtoms()))
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        order = float(bond.GetBondTypeAsDouble())
        matrix[begin, end] = order
        matrix[end, begin] = order
    return matrix


def _fragment_ids(mol: Chem.Mol) -> list[int]:
    fragment_ids = [-1] * mol.GetNumAtoms()
    for fragment_id, atoms in enumerate(Chem.GetMolFrags(mol)):
        for atom_idx in atoms:
            fragment_ids[int(atom_idx)] = fragment_id
    return fragment_ids


def _candidate_reactant_paths(
    mol: Chem.Mol,
    begin: int,
    end: int,
    *,
    max_atoms: int = 4,
) -> tuple[tuple[int, ...], ...]:
    paths: list[tuple[int, ...]] = []
    stack: list[tuple[int, tuple[int, ...]]] = [(int(begin), (int(begin),))]
    while stack:
        atom_idx, path = stack.pop()
        if len(path) > max_atoms:
            continue
        if atom_idx == end:
            paths.append(path)
            continue
        atom = mol.GetAtomWithIdx(atom_idx)
        for neighbor in atom.GetNeighbors():
            neighbor_idx = int(neighbor.GetIdx())
            if neighbor_idx in path:
                continue
            stack.append((neighbor_idx, (*path, neighbor_idx)))

    paths.sort(key=lambda path: (len(path), path))
    return tuple(paths)


def _reaction_core_atoms(
    diene_path: Sequence[int],
    dienophile_path: Sequence[int],
) -> tuple[int, int, int, int, int, int]:
    return cast(
        tuple[int, int, int, int, int, int],
        tuple(
            int(atom_idx) for atom_idx in (*dienophile_path[:1], *diene_path, *dienophile_path[1:])
        ),
    )


def _is_conjugated_four_atom_path(mol: Chem.Mol, path: Sequence[int]) -> bool:
    if len(path) != 4:
        return False
    bond_orders = []
    for begin, end in zip(path[:-1], path[1:], strict=True):
        bond = mol.GetBondBetweenAtoms(int(begin), int(end))
        if bond is None:
            return False
        bond_orders.append(float(bond.GetBondTypeAsDouble()))
    return bond_orders[0] > 1.0 and bond_orders[1] <= 1.0 and bond_orders[2] > 1.0


def _has_multiple_bond(mol: Chem.Mol, begin: int, end: int) -> bool:
    bond = mol.GetBondBetweenAtoms(begin, end)
    return bond is not None and float(bond.GetBondTypeAsDouble()) > 1.0


def _order_forming_bonds_for_paths(
    forming_bonds: Sequence[tuple[int, int]],
    diene_path: Sequence[int],
    dienophile_path: Sequence[int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    diene_ends = {int(diene_path[0]), int(diene_path[-1])}
    dienophile_ends = {int(dienophile_path[0]), int(dienophile_path[-1])}
    ordered: list[tuple[int, int]] = []
    for diene_atom, dienophile_atom in zip(
        (int(diene_path[0]), int(diene_path[-1])),
        (int(dienophile_path[0]), int(dienophile_path[-1])),
        strict=True,
    ):
        if (diene_atom, dienophile_atom) in forming_bonds:
            ordered.append((diene_atom, dienophile_atom))
        elif (dienophile_atom, diene_atom) in forming_bonds:
            ordered.append((dienophile_atom, diene_atom))
    if len(ordered) == 2:
        return (ordered[0], ordered[1])
    unordered = []
    for begin, end in forming_bonds:
        if {begin, end} <= diene_ends | dienophile_ends:
            unordered.append((int(begin), int(end)))
    if len(unordered) != 2:
        raise ValueError("Could not order 4+2 forming bonds from diene/dienophile paths.")
    return (unordered[0], unordered[1])


def _orient_paths_by_forming_bonds(
    forming_bonds: Sequence[tuple[int, int]],
    diene_path: Sequence[int],
    dienophile_path: Sequence[int],
) -> tuple[tuple[int, int, int, int], tuple[int, int], tuple[tuple[int, int], tuple[int, int]]]:
    diene_candidates = (tuple(map(int, diene_path)), tuple(map(int, reversed(diene_path))))
    dienophile_candidates = (
        tuple(map(int, dienophile_path)),
        tuple(map(int, reversed(dienophile_path))),
    )
    forming_bond_sets = {frozenset((begin, end)) for begin, end in forming_bonds}
    for diene_candidate in diene_candidates:
        for dienophile_candidate in dienophile_candidates:
            expected_bonds = (
                frozenset((diene_candidate[0], dienophile_candidate[0])),
                frozenset((diene_candidate[-1], dienophile_candidate[-1])),
            )
            if set(expected_bonds) == forming_bond_sets:
                ordered_bonds = _order_forming_bonds_for_paths(
                    forming_bonds,
                    diene_candidate,
                    dienophile_candidate,
                )
                return (
                    cast(tuple[int, int, int, int], diene_candidate),
                    cast(tuple[int, int], dienophile_candidate),
                    ordered_bonds,
                )
    raise ValueError("Could not orient 4+2 diene/dienophile paths from forming bonds.")


def _ensure_force_field_properties(
    mol: Chem.Mol,
    *,
    force_field: ValidForceField,
    converged: bool,
    overwrite_converged: bool = False,
) -> Chem.Mol:
    ensured = Chem.Mol(mol)
    for conf in ensured.GetConformers():
        _annotate_conformer(
            conf,
            force_field=_conformer_force_field(conf, force_field),
            energy=_conformer_energy(conf, default=0.0),
            converged=(
                converged
                if overwrite_converged or not conf.HasProp("Converged")
                else conf.GetBoolProp("Converged")
            ),
        )
    return ensured


def _conformer_force_field(conf: Chem.Conformer, default: ValidForceField) -> ValidForceField:
    if conf.HasProp("ForceField"):
        force_field = conf.GetProp("ForceField")
        if force_field in ("gfnff", "uff", "mmff94"):
            return force_field
    return default


def _conformer_energy(conf: Chem.Conformer, *, default: float) -> float:
    if conf.HasProp("Energy"):
        return float(conf.GetDoubleProp("Energy"))
    if conf.HasProp("energy"):
        return float(conf.GetDoubleProp("energy"))
    return default


def _annotate_conformer(
    conf: Chem.Conformer,
    *,
    force_field: ValidForceField,
    energy: float,
    converged: bool,
) -> None:
    conf.SetProp("ForceField", force_field)
    conf.SetDoubleProp("Energy", float(energy))
    conf.SetBoolProp("Converged", bool(converged))
