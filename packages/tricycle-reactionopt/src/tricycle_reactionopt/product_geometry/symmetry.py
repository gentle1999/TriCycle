"""Reaction-coordinate symmetry and substituent mappings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from itertools import product as cartesian_product

import numpy as np
from rdkit import Chem

from .force_fields import GeometricConstraint
from .geometry import FourPlusTwoTopology
from .settings import (
    _DIRECTIONAL_HYDROGEN_PARENT_ATOMIC_NUMS,
    _REACTION_COORDINATE_SYMMETRY_SEED_PROP,
    _REACTION_COORDINATE_SYMMETRY_TORSION_FORCE_CONSTANT,
    _REACTION_COORDINATE_SYMMETRY_TORSION_TOLERANCE,
)
from .stereo import _dihedral_from_positions, _reaction_ordered_ring_atoms, _safe_unit_vector


@dataclass(frozen=True)
class _RingSubstituentTorsionAxis:
    anchor_atom: int
    substituent_atom: int
    rotated_atoms: tuple[int, ...]


@dataclass(frozen=True)
class _SubstituentTorsionAngleSet:
    offsets: tuple[float, ...]
    reaction_coordinate_symmetric: bool = False


@dataclass(frozen=True)
class _ReactionCoordinateSymmetryFragmentMapping:
    atom_pair_options: tuple[tuple[tuple[int, int], ...], ...]


@dataclass(frozen=True)
class _ReactionCoordinateConformerSymmetryContext:
    mirror_pair_first_indices: np.ndarray
    mirror_pair_second_indices: np.ndarray
    score_source_indices: tuple[np.ndarray, ...]
    score_target_indices: tuple[np.ndarray, ...]


def _directional_hydrogen_indices(mol: Chem.Mol) -> tuple[int, ...]:
    directional_hydrogens: list[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1 or atom.GetDegree() != 1:
            continue
        parent = atom.GetNeighbors()[0]
        if parent.GetAtomicNum() not in _DIRECTIONAL_HYDROGEN_PARENT_ATOMIC_NUMS:
            continue
        # Multi-H donors such as NH2/NH3 have exchangeable H labels and should not
        # reintroduce fixed-atom-order phase noise.
        if _attached_hydrogen_count(parent) != 1:
            continue
        directional_hydrogens.append(atom.GetIdx())
    return tuple(directional_hydrogens)


def _attached_hydrogen_count(atom: Chem.Atom) -> int:
    return sum(1 for neighbor in atom.GetNeighbors() if neighbor.GetAtomicNum() == 1)


def _is_reaction_coordinate_symmetric_seed(conf: Chem.Conformer) -> bool:
    return bool(
        conf.HasProp(_REACTION_COORDINATE_SYMMETRY_SEED_PROP)
        and conf.GetBoolProp(_REACTION_COORDINATE_SYMMETRY_SEED_PROP)
    )


def _reaction_coordinate_internal_substituent_symmetry_angle_sets(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
    axes: Sequence[_RingSubstituentTorsionAxis],
    *,
    max_combinations: int,
    symmetry_context: _ReactionCoordinateConformerSymmetryContext | None = None,
) -> tuple[_SubstituentTorsionAngleSet, ...]:
    if max_combinations <= 0:
        return ()
    if symmetry_context is None:
        symmetry_context = _reaction_coordinate_conformer_symmetry_context(mol, topology)
    axis_entries_by_anchor: dict[int, tuple[int, _RingSubstituentTorsionAxis, float]] = {}
    for axis_idx, axis in enumerate(axes):
        angle = _reaction_coordinate_substituent_dihedral_degrees(
            mol,
            topology,
            positions,
            axis,
        )
        if angle is None:
            continue
        axis_entries_by_anchor[int(axis.anchor_atom)] = (axis_idx, axis, angle)

    pair_offset_options: list[tuple[tuple[float, ...], ...]] = []
    zero = tuple(0.0 for _ in axes)
    bridged_dienophile = _has_bridged_dienophile_substituent(mol, topology)
    dienophile_atom_set = {int(atom_idx) for atom_idx in topology.dienophile_atoms}
    for first_anchor, second_anchor in _reaction_coordinate_mirrored_ring_atom_pairs(topology):
        if bridged_dienophile and {int(first_anchor), int(second_anchor)} == dienophile_atom_set:
            continue
        first_entry = axis_entries_by_anchor.get(int(first_anchor))
        second_entry = axis_entries_by_anchor.get(int(second_anchor))
        if first_entry is None or second_entry is None:
            continue
        first_idx, _first_axis, first_angle = first_entry
        second_idx, _second_axis, second_angle = second_entry
        options: list[tuple[float, ...]] = []
        for target in _reaction_coordinate_symmetry_target_dihedral_values(
            first_angle,
            second_angle,
        ):
            offsets = list(zero)
            offsets[first_idx] = _normalize_torsion_angle_degrees(target - first_angle)
            offsets[second_idx] = _normalize_torsion_angle_degrees(-target - second_angle)
            options.append(tuple(offsets))
        if options:
            pair_offset_options.append(tuple(options))

    if not pair_offset_options:
        return ()

    scored_offsets: list[tuple[tuple[int, float, float, int], tuple[float, ...]]] = []
    seen: set[tuple[float, ...]] = set()
    order = 0

    def add_scored_offsets(offsets: Sequence[float]) -> None:
        nonlocal order
        normalized_offsets = tuple(_normalize_torsion_angle_degrees(offset) for offset in offsets)
        key = _torsion_angle_set_key(normalized_offsets)
        if key in seen:
            return
        seen.add(key)
        adjusted = _apply_ring_substituent_torsion_offsets(
            positions,
            axes,
            normalized_offsets,
        )
        conformer_rms = _reaction_coordinate_conformer_symmetry_rms_from_positions(
            mol,
            topology,
            adjusted,
            symmetry_context=symmetry_context,
        )
        legacy_error = _reaction_coordinate_internal_symmetry_error_from_positions(
            mol,
            topology,
            adjusted,
            axes,
        )
        scored_offsets.append(
            (
                (
                    0 if conformer_rms is not None else 1,
                    conformer_rms if conformer_rms is not None else float("inf"),
                    legacy_error if legacy_error is not None else float("inf"),
                    order,
                ),
                normalized_offsets,
            )
        )
        order += 1

    for _combo_idx, offset_combination in enumerate(cartesian_product(*pair_offset_options)):
        offsets = list(zero)
        for pair_offsets in offset_combination:
            offsets = [
                _normalize_torsion_angle_degrees(current + pair_offset)
                for current, pair_offset in zip(offsets, pair_offsets, strict=True)
            ]
        add_scored_offsets(offsets)

    overall_offsets = _reaction_coordinate_overall_symmetry_offset_sets(
        axes,
        max_combinations=max(max_combinations * 4, max_combinations),
    )
    for overall_offset_set in overall_offsets:
        add_scored_offsets(overall_offset_set)

    scored_offsets.sort(key=lambda item: item[0])
    return tuple(
        _SubstituentTorsionAngleSet(
            offsets,
            reaction_coordinate_symmetric=True,
        )
        for _score, offsets in scored_offsets[:max_combinations]
    )


def _reaction_coordinate_overall_symmetry_offset_sets(
    axes: Sequence[_RingSubstituentTorsionAxis],
    *,
    max_combinations: int,
) -> tuple[tuple[float, ...], ...]:
    if not axes or max_combinations <= 0:
        return ()
    zero = tuple(0.0 for _axis in axes)
    offsets_by_axis = (
        0.0,
        15.0,
        -15.0,
        30.0,
        -30.0,
        45.0,
        -45.0,
        60.0,
        -60.0,
        90.0,
        -90.0,
        120.0,
        -120.0,
        180.0,
    )
    offset_sets: list[tuple[float, ...]] = []
    seen: set[tuple[float, ...]] = set()

    def append(offsets: Sequence[float]) -> bool:
        key = _torsion_angle_set_key(offsets)
        if key in seen:
            return False
        seen.add(key)
        offset_sets.append(tuple(offsets))
        return len(offset_sets) >= max_combinations

    for first_idx, second_idx in combinations(range(len(axes)), 2):
        for first_offset in offsets_by_axis:
            for second_offset in offsets_by_axis:
                if abs(first_offset) <= 1.0e-8 and abs(second_offset) <= 1.0e-8:
                    continue
                offsets = list(zero)
                offsets[first_idx] = first_offset
                offsets[second_idx] = second_offset
                if append(offsets):
                    return tuple(offset_sets)
    for axis_idx in range(len(axes)):
        for offset in offsets_by_axis:
            if abs(offset) <= 1.0e-8:
                continue
            offsets = list(zero)
            offsets[axis_idx] = offset
            if append(offsets):
                return tuple(offset_sets)
    return tuple(offset_sets)


def _reaction_coordinate_symmetry_target_dihedral_values(
    first_angle: float,
    second_angle: float,
) -> tuple[float, ...]:
    values: list[float] = []
    seen: set[float] = set()

    def append(value: float) -> None:
        normalized = _normalize_torsion_angle_degrees(value)
        key = round(normalized, 6)
        if key in seen:
            return
        seen.add(key)
        values.append(normalized)

    target_angle = _circular_mean_degrees((first_angle, -second_angle))
    if target_angle is not None:
        append(target_angle)
        append(target_angle + 180.0)

    for value in (
        0.0,
        30.0,
        -30.0,
        60.0,
        -60.0,
        90.0,
        -90.0,
        120.0,
        -120.0,
        150.0,
        -150.0,
        180.0,
    ):
        append(value)
    return tuple(values)


def _apply_ring_substituent_torsion_offsets(
    positions: np.ndarray,
    axes: Sequence[_RingSubstituentTorsionAxis],
    offsets: Sequence[float],
) -> np.ndarray:
    adjusted = np.asarray(positions, dtype=float).copy()
    for axis, angle_degrees in zip(axes, offsets, strict=True):
        if abs(float(angle_degrees)) <= 1.0e-8:
            continue
        adjusted = _rotate_positions_about_axis(
            adjusted,
            atom_indices=axis.rotated_atoms,
            axis_begin=adjusted[int(axis.anchor_atom)],
            axis_end=adjusted[int(axis.substituent_atom)],
            angle_degrees=float(angle_degrees),
        )
    return adjusted


def _symmetrize_reaction_coordinate_internal_substituent_positions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
) -> np.ndarray:
    axes = _ring_substituent_torsion_axes(mol, topology)
    if not axes:
        return positions
    angle_sets = _reaction_coordinate_internal_substituent_symmetry_angle_sets(
        mol,
        topology,
        positions,
        axes,
        max_combinations=1,
        symmetry_context=_reaction_coordinate_conformer_symmetry_context(mol, topology),
    )
    if not angle_sets:
        return positions

    return _apply_ring_substituent_torsion_offsets(
        positions,
        axes,
        angle_sets[0].offsets,
    )


def _has_bridged_dienophile_substituent(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> bool:
    if len(topology.dienophile_atoms) != 2:
        return False
    first_anchor, second_anchor = (int(atom_idx) for atom_idx in topology.dienophile_atoms)
    first_substituent = _dienophile_planar_substituent_atom(
        mol,
        topology,
        anchor_atom=first_anchor,
    )
    second_substituent = _dienophile_planar_substituent_atom(
        mol,
        topology,
        anchor_atom=second_anchor,
    )
    if first_substituent is None or second_substituent is None:
        return False

    ring_atom_set = {int(atom_idx) for atom_idx in topology.ring_atoms}
    visited = {int(first_substituent)}
    stack = [int(first_substituent)]
    while stack:
        atom_idx = int(stack.pop())
        for neighbor in mol.GetAtomWithIdx(atom_idx).GetNeighbors():
            neighbor_idx = int(neighbor.GetIdx())
            if neighbor_idx in ring_atom_set or neighbor_idx in visited:
                continue
            if neighbor_idx == int(second_substituent):
                return True
            visited.add(neighbor_idx)
            stack.append(neighbor_idx)
    return False


def _dienophile_planar_substituent_atom(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    anchor_atom: int,
) -> int | None:
    ring_atom_set = {int(atom_idx) for atom_idx in topology.ring_atoms}
    best_atom: int | None = None
    best_score: tuple[int, int, int, int, int] | None = None
    for neighbor in mol.GetAtomWithIdx(int(anchor_atom)).GetNeighbors():
        atom_idx = int(neighbor.GetIdx())
        if atom_idx in ring_atom_set or neighbor.GetAtomicNum() <= 1:
            continue
        bond = mol.GetBondBetweenAtoms(int(anchor_atom), atom_idx)
        if bond is None or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        score = _dienophile_planar_substituent_atom_score(
            mol,
            anchor_atom=int(anchor_atom),
            substituent_atom=atom_idx,
        )
        if score[0] == 0:
            continue
        if best_score is None or score > best_score:
            best_score = score
            best_atom = atom_idx
    return best_atom


def _dienophile_planar_substituent_atom_score(
    mol: Chem.Mol,
    *,
    anchor_atom: int,
    substituent_atom: int,
) -> tuple[int, int, int, int, int]:
    substituent = mol.GetAtomWithIdx(int(substituent_atom))
    best_pi_score = 0
    best_hetero_pi_score = 0
    for bond in substituent.GetBonds():
        other = bond.GetOtherAtom(substituent)
        other_idx = int(other.GetIdx())
        if other_idx == int(anchor_atom) or other.GetAtomicNum() <= 1:
            continue
        if float(bond.GetBondTypeAsDouble()) <= 1.1:
            continue
        best_pi_score = 1
        best_hetero_pi_score = max(best_hetero_pi_score, int(other.GetAtomicNum() not in {6}))
    return (
        best_pi_score,
        best_hetero_pi_score,
        int(substituent.GetAtomicNum() not in {6}),
        int(substituent.GetAtomicNum()),
        -int(substituent_atom),
    )


def _circular_mean_degrees(angles: Sequence[float]) -> float | None:
    if not angles:
        return None
    radians = np.deg2rad(np.asarray(tuple(float(angle) for angle in angles), dtype=float))
    vector = np.array([np.cos(radians).sum(), np.sin(radians).sum()], dtype=float)
    if float(np.linalg.norm(vector)) <= 1.0e-8:
        return None
    return _normalize_torsion_angle_degrees(np.rad2deg(np.arctan2(vector[1], vector[0])))


def _reaction_coordinate_mirrored_ring_atom_pairs(
    topology: FourPlusTwoTopology,
) -> tuple[tuple[int, int], ...]:
    ordered_ring_atoms = _reaction_ordered_ring_atoms(topology)
    return (
        (int(ordered_ring_atoms[0]), int(ordered_ring_atoms[5])),
        (int(ordered_ring_atoms[1]), int(ordered_ring_atoms[4])),
        (int(ordered_ring_atoms[2]), int(ordered_ring_atoms[3])),
    )


def _reaction_coordinate_internal_symmetry_error_from_positions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
    axes: Sequence[_RingSubstituentTorsionAxis] | None = None,
) -> float | None:
    pair_errors = _reaction_coordinate_internal_symmetry_pair_errors(
        mol,
        topology,
        positions,
        axes,
    )
    if not pair_errors:
        return None
    dienophile_atom_set = {int(atom_idx) for atom_idx in topology.dienophile_atoms}
    for pair, error in pair_errors:
        if {int(atom_idx) for atom_idx in pair} == dienophile_atom_set:
            return error
    return max(error for _pair, error in pair_errors)


def _reaction_coordinate_conformer_symmetry_rms_from_positions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
    *,
    symmetry_context: _ReactionCoordinateConformerSymmetryContext | None = None,
) -> float | None:
    context = (
        symmetry_context
        if symmetry_context is not None
        else _reaction_coordinate_conformer_symmetry_context(mol, topology)
    )
    if context is None:
        return None
    reflection = _reaction_coordinate_conformer_symmetry_reflection_plane(
        positions,
        context,
    )
    if reflection is None:
        return None
    plane_origin, plane_normal = reflection
    reflected = _reflect_positions_across_plane(positions, plane_origin, plane_normal)

    best_rms = float("inf")
    for source_indices, target_indices in zip(
        context.score_source_indices,
        context.score_target_indices,
        strict=True,
    ):
        deltas = reflected[source_indices] - positions[target_indices]
        rms = float(np.sqrt(np.mean(np.sum(deltas * deltas, axis=1))))
        best_rms = min(best_rms, rms)

    if not np.isfinite(best_rms):
        return None
    return best_rms


def _reaction_coordinate_conformer_symmetry_context(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> _ReactionCoordinateConformerSymmetryContext | None:
    fragment_mappings = _reaction_coordinate_conformer_symmetry_atom_pair_options(
        mol,
        topology,
    )
    if not fragment_mappings:
        return None
    mirrored_ring_pairs = _reaction_coordinate_mirrored_ring_atom_pairs(topology)
    mirror_pair_first_indices = np.asarray(
        [int(first_atom) for first_atom, _second_atom in mirrored_ring_pairs],
        dtype=int,
    )
    mirror_pair_second_indices = np.asarray(
        [int(second_atom) for _first_atom, second_atom in mirrored_ring_pairs],
        dtype=int,
    )

    score_source_indices: list[np.ndarray] = []
    score_target_indices: list[np.ndarray] = []
    for option_indices in cartesian_product(
        *(range(len(mapping.atom_pair_options)) for mapping in fragment_mappings)
    ):
        selected_pairs: list[tuple[int, int]] = []
        for mapping, option_idx in zip(fragment_mappings, option_indices, strict=True):
            selected_pairs.extend(mapping.atom_pair_options[option_idx])
        if not selected_pairs:
            continue
        score_source_indices.append(
            np.asarray([int(source) for source, _target in selected_pairs], dtype=int)
        )
        score_target_indices.append(
            np.asarray([int(target) for _source, target in selected_pairs], dtype=int)
        )

    if not score_source_indices:
        return None
    return _ReactionCoordinateConformerSymmetryContext(
        mirror_pair_first_indices=mirror_pair_first_indices,
        mirror_pair_second_indices=mirror_pair_second_indices,
        score_source_indices=tuple(score_source_indices),
        score_target_indices=tuple(score_target_indices),
    )


def _reaction_coordinate_conformer_symmetry_reflection_plane(
    positions: np.ndarray,
    context: _ReactionCoordinateConformerSymmetryContext,
) -> tuple[np.ndarray, np.ndarray] | None:
    first_positions = positions[context.mirror_pair_first_indices]
    second_positions = positions[context.mirror_pair_second_indices]
    if first_positions.shape != second_positions.shape or first_positions.shape[0] == 0:
        return None

    midpoints = 0.5 * (first_positions + second_positions)
    plane_origin = midpoints.mean(axis=0)
    pair_vectors = first_positions - second_positions
    pair_norms = np.linalg.norm(pair_vectors, axis=1)
    if not np.any(pair_norms > 1.0e-8):
        return None
    reference_vector = pair_vectors[int(np.argmax(pair_norms))]
    normal = np.zeros(3, dtype=float)
    for pair_vector, pair_norm in zip(pair_vectors, pair_norms, strict=True):
        if float(pair_norm) <= 1.0e-8:
            continue
        unit_vector = pair_vector / float(pair_norm)
        if float(np.dot(unit_vector, reference_vector)) < 0.0:
            unit_vector = -unit_vector
        normal += unit_vector
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1.0e-8:
        normal = reference_vector
        normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1.0e-8:
        return None
    return plane_origin, normal / normal_norm


def _reflect_positions_across_plane(
    positions: np.ndarray,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
) -> np.ndarray:
    signed_distances = (positions - plane_origin) @ plane_normal
    return positions - 2.0 * signed_distances[:, np.newaxis] * plane_normal


def _reaction_coordinate_conformer_symmetry_atom_pair_options(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[_ReactionCoordinateSymmetryFragmentMapping, ...]:
    ring_atom_set = {int(atom_idx) for atom_idx in topology.ring_atoms}
    fragments_by_anchor: dict[int, list[tuple[int, ...]]] = {}
    for fragment_atoms, anchor_atoms in _non_ring_fragments_with_ring_anchors(
        mol,
        topology.ring_atoms,
    ):
        if len(anchor_atoms) != 1:
            continue
        anchor_atom = int(anchor_atoms[0])
        if anchor_atom not in ring_atom_set:
            continue
        if not _has_heavy_atom(mol, fragment_atoms):
            continue
        fragments_by_anchor.setdefault(anchor_atom, []).append(
            tuple(int(idx) for idx in fragment_atoms)
        )

    mappings: list[_ReactionCoordinateSymmetryFragmentMapping] = []
    for first_anchor, second_anchor in _reaction_coordinate_mirrored_ring_atom_pairs(topology):
        first_fragments = fragments_by_anchor.get(int(first_anchor), [])
        second_fragments = fragments_by_anchor.get(int(second_anchor), [])
        if len(first_fragments) != 1 or len(second_fragments) != 1:
            continue
        pair_options = _reaction_coordinate_fragment_atom_pair_options(
            mol,
            first_fragments[0],
            second_fragments[0],
        )
        if not pair_options:
            continue
        mappings.append(
            _ReactionCoordinateSymmetryFragmentMapping(
                atom_pair_options=pair_options,
            )
        )
    return tuple(mappings)


def _reaction_coordinate_fragment_atom_pair_options(
    mol: Chem.Mol,
    first_fragment: Sequence[int],
    second_fragment: Sequence[int],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    first_atoms = tuple(sorted(int(atom_idx) for atom_idx in first_fragment))
    second_atoms = tuple(sorted(int(atom_idx) for atom_idx in second_fragment))
    if not first_atoms or len(first_atoms) != len(second_atoms):
        return ()

    directional_hydrogen_set = set(_directional_hydrogen_indices(mol))
    first_heavy = tuple(
        atom_idx for atom_idx in first_atoms if mol.GetAtomWithIdx(atom_idx).GetAtomicNum() > 1
    )
    second_heavy = tuple(
        atom_idx for atom_idx in second_atoms if mol.GetAtomWithIdx(atom_idx).GetAtomicNum() > 1
    )
    first_directional_h = tuple(
        atom_idx for atom_idx in first_atoms if atom_idx in directional_hydrogen_set
    )
    second_directional_h = tuple(
        atom_idx for atom_idx in second_atoms if atom_idx in directional_hydrogen_set
    )
    if len(first_heavy) != len(second_heavy) or len(first_directional_h) != len(
        second_directional_h
    ):
        return ()
    first_scored_atoms = (*first_heavy, *first_directional_h)
    if not first_scored_atoms:
        return ()

    first_signature = sorted(
        _fragment_atom_mapping_signature(mol, atom_idx, first_atoms) for atom_idx in first_atoms
    )
    second_signature = sorted(
        _fragment_atom_mapping_signature(mol, atom_idx, second_atoms) for atom_idx in second_atoms
    )
    if first_signature != second_signature:
        return ()

    candidate_targets_by_source: dict[int, tuple[int, ...]] = {}
    for source_atom in first_atoms:
        source_signature = _fragment_atom_mapping_signature(mol, source_atom, first_atoms)
        targets = tuple(
            target_atom
            for target_atom in second_atoms
            if _fragment_atom_mapping_signature(mol, target_atom, second_atoms) == source_signature
        )
        if not targets:
            return ()
        candidate_targets_by_source[source_atom] = targets

    atom_order = tuple(
        sorted(
            first_atoms,
            key=lambda atom_idx: (
                len(candidate_targets_by_source[atom_idx]),
                -int(mol.GetAtomWithIdx(atom_idx).GetAtomicNum() > 1),
                atom_idx,
            ),
        )
    )
    mappings: list[dict[int, int]] = []
    _enumerate_fragment_isomorphisms(
        mol,
        first_atoms=first_atoms,
        atom_order=atom_order,
        candidate_targets_by_source=candidate_targets_by_source,
        partial_mapping={},
        used_targets=set(),
        mappings=mappings,
        max_mappings=24,
    )

    pair_options: list[tuple[tuple[int, int], ...]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for mapping in mappings:
        if any(atom_idx not in mapping for atom_idx in first_scored_atoms):
            continue
        pairs = tuple((source, mapping[source]) for source in first_scored_atoms)
        key = tuple(sorted(pairs))
        if key in seen:
            continue
        seen.add(key)
        pair_options.append(pairs)
    return tuple(pair_options)


def _fragment_atom_mapping_signature(
    mol: Chem.Mol,
    atom_idx: int,
    fragment_atoms: Sequence[int],
) -> tuple[int, int, tuple[tuple[int, int, int], ...]]:
    fragment_atom_set = {int(idx) for idx in fragment_atoms}
    atom = mol.GetAtomWithIdx(int(atom_idx))
    neighbor_signatures: list[tuple[int, int, int]] = []
    for neighbor in atom.GetNeighbors():
        neighbor_idx = int(neighbor.GetIdx())
        if neighbor_idx not in fragment_atom_set:
            continue
        bond = mol.GetBondBetweenAtoms(int(atom_idx), neighbor_idx)
        bond_order = int(round(float(bond.GetBondTypeAsDouble()) * 10.0)) if bond else 0
        neighbor_signatures.append((neighbor.GetAtomicNum(), neighbor.GetDegree(), bond_order))
    return (
        atom.GetAtomicNum(),
        atom.GetFormalCharge(),
        tuple(sorted(neighbor_signatures)),
    )


def _enumerate_fragment_isomorphisms(
    mol: Chem.Mol,
    *,
    first_atoms: Sequence[int],
    atom_order: Sequence[int],
    candidate_targets_by_source: Mapping[int, Sequence[int]],
    partial_mapping: dict[int, int],
    used_targets: set[int],
    mappings: list[dict[int, int]],
    max_mappings: int,
) -> None:
    if len(mappings) >= max_mappings:
        return
    if len(partial_mapping) == len(first_atoms):
        mappings.append(dict(partial_mapping))
        return

    source_atom = int(atom_order[len(partial_mapping)])
    for target_atom in candidate_targets_by_source[source_atom]:
        target_atom = int(target_atom)
        if target_atom in used_targets:
            continue
        if not _fragment_mapping_is_compatible(
            mol,
            source_atom=source_atom,
            target_atom=target_atom,
            partial_mapping=partial_mapping,
        ):
            continue
        partial_mapping[source_atom] = target_atom
        used_targets.add(target_atom)
        _enumerate_fragment_isomorphisms(
            mol,
            first_atoms=first_atoms,
            atom_order=atom_order,
            candidate_targets_by_source=candidate_targets_by_source,
            partial_mapping=partial_mapping,
            used_targets=used_targets,
            mappings=mappings,
            max_mappings=max_mappings,
        )
        used_targets.remove(target_atom)
        del partial_mapping[source_atom]


def _fragment_mapping_is_compatible(
    mol: Chem.Mol,
    *,
    source_atom: int,
    target_atom: int,
    partial_mapping: Mapping[int, int],
) -> bool:
    for mapped_source, mapped_target in partial_mapping.items():
        source_bond = mol.GetBondBetweenAtoms(int(source_atom), int(mapped_source))
        target_bond = mol.GetBondBetweenAtoms(int(target_atom), int(mapped_target))
        if (source_bond is None) != (target_bond is None):
            return False
        if source_bond is None or target_bond is None:
            continue
        if source_bond.GetBondType() != target_bond.GetBondType():
            return False
    return True


def _reaction_coordinate_internal_symmetry_pair_errors(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
    axes: Sequence[_RingSubstituentTorsionAxis] | None = None,
) -> tuple[tuple[tuple[int, int], float], ...]:
    axis_entries_by_anchor: dict[int, float] = {}
    effective_axes = axes if axes is not None else _ring_substituent_torsion_axes(mol, topology)
    for axis in effective_axes:
        angle = _reaction_coordinate_substituent_dihedral_degrees(
            mol,
            topology,
            positions,
            axis,
        )
        if angle is None:
            continue
        axis_entries_by_anchor[int(axis.anchor_atom)] = angle

    errors: list[tuple[tuple[int, int], float]] = []
    bridged_dienophile = _has_bridged_dienophile_substituent(mol, topology)
    dienophile_atom_set = {int(atom_idx) for atom_idx in topology.dienophile_atoms}
    for first_anchor, second_anchor in _reaction_coordinate_mirrored_ring_atom_pairs(topology):
        if bridged_dienophile and {int(first_anchor), int(second_anchor)} == dienophile_atom_set:
            continue
        first_angle = axis_entries_by_anchor.get(int(first_anchor))
        second_angle = axis_entries_by_anchor.get(int(second_anchor))
        if first_angle is None or second_angle is None:
            continue
        errors.append(
            (
                (int(first_anchor), int(second_anchor)),
                abs(_normalize_torsion_angle_degrees(float(first_angle) + float(second_angle))),
            )
        )
    return tuple(errors)


def _reaction_coordinate_substituent_dihedral_degrees(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
    axis: _RingSubstituentTorsionAxis,
) -> float | None:
    atoms = _reaction_coordinate_substituent_dihedral_atoms(
        mol,
        topology,
        positions,
        axis,
    )
    if atoms is None:
        return None
    return _normalize_torsion_angle_degrees(
        _dihedral_from_positions(tuple(positions[int(atom_idx)] for atom_idx in atoms))
    )


def _reaction_coordinate_symmetric_seed_torsion_constraints(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    tolerance: float = _REACTION_COORDINATE_SYMMETRY_TORSION_TOLERANCE,
    force_constant: float = _REACTION_COORDINATE_SYMMETRY_TORSION_FORCE_CONSTANT,
) -> tuple[GeometricConstraint, ...]:
    if mol.GetNumConformers() != 1:
        return ()
    conf = mol.GetConformer(0)
    if not _is_reaction_coordinate_symmetric_seed(conf):
        return ()
    positions = np.asarray(conf.GetPositions(), dtype=float)
    constraints: list[GeometricConstraint] = []
    for axis in _ring_substituent_torsion_axes(mol, topology):
        atoms = _reaction_coordinate_substituent_dihedral_atoms(
            mol,
            topology,
            positions,
            axis,
        )
        if atoms is None:
            continue
        target = _normalize_torsion_angle_degrees(
            _dihedral_from_positions(tuple(positions[int(atom_idx)] for atom_idx in atoms))
        )
        constraints.append(
            GeometricConstraint(
                atoms=atoms,
                target=target,
                tolerance=tolerance,
                force_constant=force_constant,
            )
        )
    return tuple(constraints)


def _reaction_coordinate_substituent_dihedral_atoms(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
    axis: _RingSubstituentTorsionAxis,
) -> tuple[int, int, int, int] | None:
    axis_begin = positions[int(axis.anchor_atom)]
    axis_end = positions[int(axis.substituent_atom)]
    axis_vector = axis_end - axis_begin
    axis_unit = _safe_unit_vector(axis_vector)
    if float(np.linalg.norm(axis_unit)) <= 1.0e-8:
        return None

    reference_atom = _reaction_coordinate_reference_atom(
        positions,
        topology,
        anchor_atom=axis.anchor_atom,
    )
    if reference_atom is None or reference_atom == int(axis.substituent_atom):
        return None
    reference_perpendicular = _vector_component_perpendicular_to_axis(
        positions[int(reference_atom)] - axis_begin,
        axis_unit,
    )
    if float(np.linalg.norm(reference_perpendicular)) <= 1.0e-8:
        return None

    orientation_atom = _reaction_coordinate_substituent_orientation_atom(
        mol,
        positions,
        axis,
        axis_begin=axis_begin,
        axis_unit=axis_unit,
    )
    if orientation_atom is None:
        return None
    orientation_vector = positions[orientation_atom] - axis_begin
    orientation_perpendicular = _vector_component_perpendicular_to_axis(
        orientation_vector,
        axis_unit,
    )
    if float(np.linalg.norm(orientation_perpendicular)) <= 1.0e-8:
        return None
    atoms = (
        int(reference_atom),
        int(axis.anchor_atom),
        int(axis.substituent_atom),
        int(orientation_atom),
    )
    if len(set(atoms)) != 4:
        return None
    return atoms


def _reaction_coordinate_reference_atom(
    positions: np.ndarray,
    topology: FourPlusTwoTopology,
    *,
    anchor_atom: int,
) -> int | None:
    anchor_atom = int(anchor_atom)
    for begin, end in topology.forming_bonds:
        if anchor_atom == int(begin):
            return int(end)
        if anchor_atom == int(end):
            return int(begin)

    forming_atoms = tuple(
        dict.fromkeys(
            int(atom_idx)
            for forming_bond in topology.forming_bonds
            for atom_idx in forming_bond
            if int(atom_idx) != anchor_atom
        )
    )
    if not forming_atoms:
        return None
    anchor_position = positions[anchor_atom]
    return min(
        forming_atoms,
        key=lambda atom_idx: float(np.linalg.norm(positions[int(atom_idx)] - anchor_position)),
    )


def _reaction_coordinate_substituent_orientation_atom(
    mol: Chem.Mol,
    positions: np.ndarray,
    axis: _RingSubstituentTorsionAxis,
    *,
    axis_begin: np.ndarray,
    axis_unit: np.ndarray,
) -> int | None:
    best_atom: int | None = None
    best_score: tuple[int, int, int, int, int, float, int] | None = None
    for atom_idx in axis.rotated_atoms:
        atom_idx = int(atom_idx)
        if atom_idx == int(axis.substituent_atom):
            continue
        perpendicular = _vector_component_perpendicular_to_axis(
            positions[atom_idx] - axis_begin,
            axis_unit,
        )
        perpendicular_norm = float(np.linalg.norm(perpendicular))
        if perpendicular_norm <= 1.0e-8:
            continue
        score = _reaction_coordinate_substituent_orientation_atom_score(
            mol,
            axis,
            atom_idx=atom_idx,
            perpendicular_norm=perpendicular_norm,
        )
        if best_score is None or score > best_score:
            best_score = score
            best_atom = atom_idx
    return best_atom


def _reaction_coordinate_substituent_orientation_atom_score(
    mol: Chem.Mol,
    axis: _RingSubstituentTorsionAxis,
    *,
    atom_idx: int,
    perpendicular_norm: float,
) -> tuple[int, int, int, int, int, float, int]:
    atom = mol.GetAtomWithIdx(int(atom_idx))
    bond = mol.GetBondBetweenAtoms(int(axis.substituent_atom), int(atom_idx))
    is_direct_neighbor = int(bond is not None)
    bond_order = float(bond.GetBondTypeAsDouble()) if bond is not None else 0.0
    is_multiple_bond = int(bond_order > 1.1)
    is_heavy = int(atom.GetAtomicNum() > 1)
    is_hetero = int(atom.GetAtomicNum() not in {1, 6})
    return (
        is_direct_neighbor,
        int(is_multiple_bond and is_hetero),
        is_hetero,
        is_multiple_bond,
        is_heavy,
        float(perpendicular_norm),
        -int(atom_idx),
    )


def _vector_component_perpendicular_to_axis(
    vector: np.ndarray, axis_unit: np.ndarray
) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    axis_unit = _safe_unit_vector(axis_unit)
    return vector - axis_unit * float(np.dot(vector, axis_unit))


def _torsion_angle_set_key(offsets: Sequence[float]) -> tuple[float, ...]:
    return tuple(round(_normalize_torsion_angle_degrees(offset), 6) for offset in offsets)


def _normalize_torsion_angle_degrees(angle_degrees: float) -> float:
    normalized = (float(angle_degrees) + 180.0) % 360.0 - 180.0
    if abs(normalized) <= 1.0e-8:
        return 0.0
    if abs(abs(normalized) - 180.0) <= 1.0e-8:
        return 180.0
    return normalized


def _rotate_positions_about_axis(
    positions: np.ndarray,
    *,
    atom_indices: Sequence[int],
    axis_begin: np.ndarray,
    axis_end: np.ndarray,
    angle_degrees: float,
) -> np.ndarray:
    axis = np.asarray(axis_end, dtype=float) - np.asarray(axis_begin, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm <= 1.0e-8:
        return positions
    unit = axis / norm
    theta = np.deg2rad(angle_degrees)
    cos_theta = float(np.cos(theta))
    sin_theta = float(np.sin(theta))
    shifted = positions[list(atom_indices)] - axis_begin
    rotated = (
        shifted * cos_theta
        + np.cross(unit, shifted) * sin_theta
        + unit * np.sum(shifted * unit, axis=1)[:, None] * (1.0 - cos_theta)
    )
    updated = positions.copy()
    updated[list(atom_indices)] = rotated + axis_begin
    return updated


def _ring_substituent_torsion_axes(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[_RingSubstituentTorsionAxis, ...]:
    ring_atoms = tuple(int(atom_idx) for atom_idx in topology.ring_atoms)
    ring_atom_set = set(ring_atoms)
    fragment_anchor_counts = _non_ring_atom_anchor_counts(mol, ring_atoms)
    axes: list[_RingSubstituentTorsionAxis] = []
    for anchor_atom in _prioritized_substituent_anchor_atoms(topology):
        atom = mol.GetAtomWithIdx(anchor_atom)
        for neighbor in atom.GetNeighbors():
            substituent_atom = int(neighbor.GetIdx())
            if substituent_atom in ring_atom_set:
                continue
            bond = mol.GetBondBetweenAtoms(anchor_atom, substituent_atom)
            if bond is None or not _is_rotatable_ring_substituent_bond(bond):
                continue
            rotated_atoms = _substituent_atoms_for_ring_axis(
                mol,
                ring_atom_set=ring_atom_set,
                substituent_atom=substituent_atom,
                anchor_atom=anchor_atom,
            )
            if any(fragment_anchor_counts.get(atom_idx, 1) > 1 for atom_idx in rotated_atoms):
                continue
            if _has_heavy_atom(mol, rotated_atoms):
                axes.append(
                    _RingSubstituentTorsionAxis(
                        anchor_atom=anchor_atom,
                        substituent_atom=substituent_atom,
                        rotated_atoms=rotated_atoms,
                    )
                )
    return tuple(axes)


def _non_ring_atom_anchor_counts(
    mol: Chem.Mol,
    ring_atoms: Sequence[int],
) -> dict[int, int]:
    anchor_counts: dict[int, int] = {}
    for fragment_atoms, anchor_atoms in _non_ring_fragments_with_ring_anchors(mol, ring_atoms):
        anchor_count = len(anchor_atoms)
        for atom_idx in fragment_atoms:
            anchor_counts[int(atom_idx)] = anchor_count
    return anchor_counts


def _prioritized_substituent_anchor_atoms(
    topology: FourPlusTwoTopology,
) -> tuple[int, ...]:
    forming_atoms = tuple(
        atom_idx
        for bond in topology.forming_bonds
        for atom_idx in bond
        if atom_idx in topology.ring_atoms
    )
    remaining = tuple(atom_idx for atom_idx in topology.ring_atoms if atom_idx not in forming_atoms)
    return tuple(dict.fromkeys((*forming_atoms, *remaining)))


def _is_rotatable_ring_substituent_bond(bond: Chem.Bond) -> bool:
    if bond.GetBondType() != Chem.BondType.SINGLE:
        return False
    if bond.IsInRing():
        return False
    return not (bond.GetBeginAtom().GetAtomicNum() == 1 or bond.GetEndAtom().GetAtomicNum() == 1)


def _substituent_atoms_for_ring_axis(
    mol: Chem.Mol,
    *,
    ring_atom_set: set[int],
    substituent_atom: int,
    anchor_atom: int,
) -> tuple[int, ...]:
    atoms: set[int] = set()
    stack = [int(substituent_atom)]
    while stack:
        atom_idx = int(stack.pop())
        if atom_idx in atoms or atom_idx in ring_atom_set:
            continue
        atoms.add(atom_idx)
        for neighbor in mol.GetAtomWithIdx(atom_idx).GetNeighbors():
            neighbor_idx = int(neighbor.GetIdx())
            if (
                neighbor_idx == anchor_atom
                or neighbor_idx in atoms
                or neighbor_idx in ring_atom_set
            ):
                continue
            stack.append(neighbor_idx)
    return tuple(sorted(atoms))


def _has_heavy_atom(mol: Chem.Mol, atom_indices: Sequence[int]) -> bool:
    return any(mol.GetAtomWithIdx(int(atom_idx)).GetAtomicNum() > 1 for atom_idx in atom_indices)


def _non_ring_fragments_with_ring_anchors(
    mol: Chem.Mol,
    ring_atoms: Sequence[int],
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    ring_atom_set = {int(atom_idx) for atom_idx in ring_atoms}
    visited: set[int] = set()
    fragments: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for atom in mol.GetAtoms():
        atom_idx = int(atom.GetIdx())
        if atom_idx in ring_atom_set or atom_idx in visited:
            continue
        fragment_atoms: set[int] = set()
        anchor_atoms: set[int] = set()
        stack = [atom_idx]
        while stack:
            current_idx = int(stack.pop())
            if current_idx in visited or current_idx in ring_atom_set:
                continue
            visited.add(current_idx)
            fragment_atoms.add(current_idx)
            for neighbor in mol.GetAtomWithIdx(current_idx).GetNeighbors():
                neighbor_idx = int(neighbor.GetIdx())
                if neighbor_idx in ring_atom_set:
                    anchor_atoms.add(neighbor_idx)
                elif neighbor_idx not in visited:
                    stack.append(neighbor_idx)
        if fragment_atoms:
            fragments.append((tuple(sorted(fragment_atoms)), tuple(sorted(anchor_atoms))))
    return tuple(fragments)
