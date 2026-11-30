"""Substituent torsion sampling with constrained relaxation."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from itertools import combinations
from typing import Any, Literal, cast

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .embedding import DEFAULT_PARAMS, fallback_embed
from .force_fields import GeometricConstraint, _add_rdkit_constraints
from .geometry import (
    FourPlusTwoTopology,
    _annotate_conformer,
    _conformer_energy,
    _conformer_force_field,
    _copy_conformer_metadata,
    _has_nonbonded_clash,
    _has_valid_bond_geometry,
)
from .settings import (
    _DEFAULT_BOND_LENGTH_RATIO_THRESHOLD,
    _DEFAULT_CLASH_DISTANCE_THRESHOLD,
    _DEFAULT_CLASH_RATIO_THRESHOLD,
    _DEFAULT_MAX_BOND_ANGLE_DEGREES,
    _DEFAULT_MIN_BOND_ANGLE_DEGREES,
    _DEFAULT_MIN_BOND_LENGTH_RATIO_THRESHOLD,
    _DEFAULT_MIN_HYDROGEN_BOND_ANGLE_DEGREES,
    _DIENOPHILE_SUBSTITUENT_PLANARITY_FORCE_CONSTANT,
    _DIENOPHILE_SUBSTITUENT_PLANARITY_TOLERANCE,
    _PRODUCT_CLEANUP_PRIORITY_PROP,
    _REACTION_COORDINATE_SYMMETRY_GROUP_PROP,
    _REACTION_COORDINATE_SYMMETRY_ORDER_PROP,
    _REACTION_COORDINATE_SYMMETRY_PRIORITY_PROP,
    _REACTION_COORDINATE_SYMMETRY_SEED_PROP,
)
from .stereo import _dihedral_deg
from .symmetry import (
    _dienophile_planar_substituent_atom,
    _has_bridged_dienophile_substituent,
    _is_reaction_coordinate_symmetric_seed,
    _is_rotatable_ring_substituent_bond,
    _non_ring_atom_anchor_counts,
    _normalize_torsion_angle_degrees,
    _reaction_coordinate_conformer_symmetry_context,
    _reaction_coordinate_conformer_symmetry_rms_from_positions,
    _reaction_coordinate_internal_substituent_symmetry_angle_sets,
    _reaction_coordinate_internal_symmetry_error_from_positions,
    _reaction_coordinate_symmetric_seed_torsion_constraints,
    _ReactionCoordinateConformerSymmetryContext,
    _ring_substituent_torsion_axes,
    _RingSubstituentTorsionAxis,
    _rotate_positions_about_axis,
    _SubstituentTorsionAngleSet,
    _torsion_angle_set_key,
)


def _sort_conformers_by_sampling_priority(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology | None = None,
) -> Chem.Mol:
    confs = list(enumerate(mol.GetConformers()))
    symmetry_context = (
        _reaction_coordinate_conformer_symmetry_context(mol, topology)
        if topology is not None
        else None
    )
    confs.sort(
        key=lambda item: (
            _conformer_sampling_priority(
                mol,
                item[1],
                topology=topology,
                symmetry_context=symmetry_context,
            ),
            item[0],
        )
    )
    sorted_mol = Chem.Mol(mol)
    sorted_mol.RemoveAllConformers()
    for _, conf in confs:
        sorted_mol.AddConformer(Chem.Conformer(conf), assignId=True)
    return sorted_mol


def _conformer_sampling_priority(
    mol: Chem.Mol,
    conf: Chem.Conformer,
    *,
    topology: FourPlusTwoTopology | None = None,
    symmetry_context: _ReactionCoordinateConformerSymmetryContext | None = None,
) -> tuple[int, int, float, int]:
    cleanup_priority = _conformer_product_cleanup_priority(conf)
    conformer_symmetry_rms = _reaction_coordinate_conformer_symmetry_rms(
        mol,
        topology,
        conf,
        symmetry_context=symmetry_context,
    )
    if conformer_symmetry_rms is not None:
        return (0, cleanup_priority, conformer_symmetry_rms, 0)
    symmetry_error = _reaction_coordinate_internal_symmetry_error(
        mol,
        topology,
        conf,
    )
    if symmetry_error is not None:
        return (1, cleanup_priority, symmetry_error, 0)
    if conf.HasProp(_REACTION_COORDINATE_SYMMETRY_PRIORITY_PROP):
        return (
            2 + int(conf.GetIntProp(_REACTION_COORDINATE_SYMMETRY_PRIORITY_PROP)),
            cleanup_priority,
            0.0,
            1,
        )
    if _is_reaction_coordinate_symmetric_seed(conf):
        return (2, cleanup_priority, 0.0, 1)
    return (3, cleanup_priority, float("inf"), 1)


def _conformer_product_cleanup_priority(conf: Chem.Conformer) -> int:
    if conf.HasProp(_PRODUCT_CLEANUP_PRIORITY_PROP):
        return int(conf.GetIntProp(_PRODUCT_CLEANUP_PRIORITY_PROP))
    return 9


def _empty_conformer_mol(mol: Chem.Mol) -> Chem.Mol:
    empty = Chem.Mol(mol)
    empty.RemoveAllConformers()
    return empty


def filter_conformers_by_clash(
    mol: Chem.Mol,
    *,
    min_vdw_ratio: float = _DEFAULT_CLASH_RATIO_THRESHOLD,
    min_distance: float = _DEFAULT_CLASH_DISTANCE_THRESHOLD,
) -> Chem.Mol:
    filtered = Chem.Mol(mol)
    filtered.RemoveAllConformers()
    excluded_pairs = _bonded_or_angle_pairs(mol)
    for conf in mol.GetConformers():
        if not _has_nonbonded_clash(
            mol,
            conf,
            excluded_pairs=excluded_pairs,
            min_vdw_ratio=min_vdw_ratio,
            min_distance=min_distance,
        ):
            filtered.AddConformer(Chem.Conformer(conf), assignId=True)
    return filtered


def filter_conformers_by_bond_geometry(
    mol: Chem.Mol,
    *,
    max_length_ratio: float = _DEFAULT_BOND_LENGTH_RATIO_THRESHOLD,
    min_length_ratio: float = _DEFAULT_MIN_BOND_LENGTH_RATIO_THRESHOLD,
    min_angle_degrees: float = _DEFAULT_MIN_BOND_ANGLE_DEGREES,
    min_hydrogen_angle_degrees: float = _DEFAULT_MIN_HYDROGEN_BOND_ANGLE_DEGREES,
    max_angle_degrees: float = _DEFAULT_MAX_BOND_ANGLE_DEGREES,
    excluded_bond_pairs: set[tuple[int, int]] | None = None,
) -> Chem.Mol:
    filtered = Chem.Mol(mol)
    filtered.RemoveAllConformers()
    excluded_pairs = excluded_bond_pairs or set()
    for conf in mol.GetConformers():
        if _has_valid_bond_geometry(
            mol,
            conf,
            max_length_ratio=max_length_ratio,
            min_length_ratio=min_length_ratio,
            min_angle_degrees=min_angle_degrees,
            min_hydrogen_angle_degrees=min_hydrogen_angle_degrees,
            max_angle_degrees=max_angle_degrees,
            excluded_bond_pairs=excluded_pairs,
        ):
            filtered.AddConformer(Chem.Conformer(conf), assignId=True)
    return filtered


def filter_conformers_by_valid_geometry(mol: Chem.Mol) -> Chem.Mol:
    return filter_conformers_by_clash(filter_conformers_by_bond_geometry(mol))


def _bonded_or_angle_pairs(mol: Chem.Mol) -> set[tuple[int, int]]:
    excluded: set[tuple[int, int]] = {
        (
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
        )
        if bond.GetBeginAtomIdx() < bond.GetEndAtomIdx()
        else (
            bond.GetEndAtomIdx(),
            bond.GetBeginAtomIdx(),
        )
        for bond in mol.GetBonds()
    }
    for atom in mol.GetAtoms():
        neighbors = [neighbor.GetIdx() for neighbor in atom.GetNeighbors()]
        for first_idx, first in enumerate(neighbors):
            for second in neighbors[first_idx + 1 :]:
                excluded.add(
                    (int(first), int(second)) if first < second else (int(second), int(first))
                )
    return excluded


def _product_embedding_frozen_atoms(topology: FourPlusTwoTopology) -> tuple[int, ...]:
    return tuple(sorted(int(atom_idx) for atom_idx in topology.ring_atoms))


def _optimize_substituent_torsion_seed_pool(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    num_threads: int,
    max_steps: int,
    fmax: float,
    apply_dienophile_planarity_constraints: bool = False,
) -> Chem.Mol:
    if mol.GetNumConformers() == 0 or max_steps <= 0:
        return _empty_conformer_mol(mol)
    constraints = tuple(
        GeometricConstraint((atom_idx,)) for atom_idx in _product_embedding_frozen_atoms(topology)
    )
    del num_threads, fmax
    if any(_is_reaction_coordinate_symmetric_seed(conf) for conf in mol.GetConformers()):
        optimized = Chem.Mol(mol)
        optimized.RemoveAllConformers()
        for conf in mol.GetConformers():
            candidate = Chem.Mol(mol)
            candidate.RemoveAllConformers()
            candidate.AddConformer(Chem.Conformer(conf), assignId=True)
            dienophile_planarity_constraints = (
                _dienophile_substituent_planarity_constraints(candidate, topology)
                if apply_dienophile_planarity_constraints
                else ()
            )
            candidate_constraints = (
                *constraints,
                *dienophile_planarity_constraints,
            )
            if _is_reaction_coordinate_symmetric_seed(conf):
                candidate_constraints = (
                    *candidate_constraints,
                    *_reaction_coordinate_symmetric_seed_torsion_constraints(
                        candidate,
                        topology,
                    ),
                )
            optimized_candidate = _rdkit_boat_restrained_optimize_keep_unconverged(
                candidate,
                force_field="uff",
                max_steps=max_steps,
                constraints=candidate_constraints,
            )
            valid_candidate = filter_conformers_by_valid_geometry(optimized_candidate)
            if valid_candidate.GetNumConformers() == 0 and _is_reaction_coordinate_symmetric_seed(
                conf
            ):
                valid_candidate = filter_conformers_by_valid_geometry(candidate)
            for optimized_conf in valid_candidate.GetConformers():
                optimized.AddConformer(Chem.Conformer(optimized_conf), assignId=True)
    else:
        optimized = _rdkit_boat_restrained_optimize_keep_unconverged(
            mol,
            force_field="uff",
            max_steps=max_steps,
            constraints=(
                *constraints,
                *(
                    _dienophile_substituent_planarity_constraints(mol, topology)
                    if apply_dienophile_planarity_constraints
                    else ()
                ),
            ),
        )
    valid = filter_conformers_by_valid_geometry(optimized)
    if valid.GetNumConformers() == 0:
        return valid
    filtered = Chem.Mol(valid)
    filtered.RemoveAllConformers()
    for conf in valid.GetConformers():
        conf_copy = Chem.Conformer(conf)
        _copy_conformer_metadata(conf, conf_copy)
        role = (
            "reaction-coordinate-symmetric-substituent-torsion-optimized-seed"
            if _is_reaction_coordinate_symmetric_seed(conf_copy)
            else "substituent-torsion-optimized-seed"
        )
        conf_copy.SetProp("TSGuessRole", role)
        filtered.AddConformer(conf_copy, assignId=True)
    return _sort_conformers_by_sampling_priority(filtered, topology=topology)


def _sample_ring_substituent_torsions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    torsion_samples: int,
    max_combinations: int,
    num_threads: int | None = None,
) -> Chem.Mol:
    seed_pool = _ensure_conformer_pool(mol, target_confs=1, num_threads=num_threads)
    axes = _ring_substituent_torsion_axes(seed_pool, topology)
    if not axes or max_combinations <= 0:
        return _empty_conformer_mol(seed_pool)

    fallback_angle_sets = _ring_substituent_torsion_angle_sets(
        axes,
        torsion_samples=torsion_samples,
        max_combinations=max_combinations,
    )
    sampled = Chem.Mol(seed_pool)
    sampled.RemoveAllConformers()
    seed_confs = tuple(seed_pool.GetConformers())
    for seed_idx, seed_conf in enumerate(seed_confs):
        remaining_slots = max_combinations - sampled.GetNumConformers()
        if remaining_slots <= 0:
            break
        remaining_seeds = len(seed_confs) - seed_idx
        seed_limit = max(1, (remaining_slots + remaining_seeds - 1) // remaining_seeds)
        angle_sets = _prioritized_ring_substituent_torsion_angle_sets(
            seed_pool,
            topology,
            seed_conf,
            axes,
            fallback_angle_sets=fallback_angle_sets,
            max_combinations=seed_limit,
        )
        for angle_idx, angle_set in enumerate(angle_sets):
            conf = Chem.Conformer(seed_conf)
            positions = np.asarray(conf.GetPositions(), dtype=float)
            rotated_positions = positions.copy()
            for axis, angle_degrees in zip(axes, angle_set.offsets, strict=True):
                if abs(angle_degrees) <= 1.0e-8:
                    continue
                rotated_positions = _rotate_positions_about_axis(
                    rotated_positions,
                    atom_indices=axis.rotated_atoms,
                    axis_begin=positions[axis.anchor_atom],
                    axis_end=positions[axis.substituent_atom],
                    angle_degrees=angle_degrees,
                )
            conf.SetPositions(rotated_positions)
            _annotate_conformer(
                conf,
                force_field=_conformer_force_field(seed_conf, "uff"),
                energy=_conformer_energy(seed_conf, default=0.0),
                converged=seed_conf.GetBoolProp("Converged")
                if seed_conf.HasProp("Converged")
                else False,
            )
            _copy_conformer_metadata(seed_conf, conf)
            if angle_set.reaction_coordinate_symmetric:
                conf.SetBoolProp(_REACTION_COORDINATE_SYMMETRY_SEED_PROP, True)
                conf.SetIntProp(_REACTION_COORDINATE_SYMMETRY_PRIORITY_PROP, 0)
                conf.SetIntProp(_REACTION_COORDINATE_SYMMETRY_GROUP_PROP, int(seed_idx))
                conf.SetIntProp(_REACTION_COORDINATE_SYMMETRY_ORDER_PROP, int(angle_idx))
                conf.SetProp(
                    "TSGuessRole",
                    "reaction-coordinate-symmetric-substituent-torsion-seed",
                )
            else:
                conf.SetProp("TSGuessRole", "substituent-torsion-seed")
            sampled.AddConformer(conf, assignId=True)
            if sampled.GetNumConformers() >= max_combinations:
                return sampled
    return sampled


def _sample_and_optimize_substituent_internal_torsions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    torsion_samples: int,
    max_combinations: int,
    num_threads: int,
    max_steps: int,
    fmax: float,
    apply_dienophile_planarity_constraints: bool = False,
) -> Chem.Mol:
    sampled = _sample_substituent_internal_torsions(
        mol,
        topology,
        torsion_samples=torsion_samples,
        max_combinations=max_combinations,
        num_threads=num_threads,
    )
    if sampled.GetNumConformers() == 0:
        return sampled
    optimized = _optimize_substituent_torsion_seed_pool(
        sampled,
        topology,
        num_threads=num_threads,
        max_steps=max_steps,
        fmax=fmax,
        apply_dienophile_planarity_constraints=apply_dienophile_planarity_constraints,
    )
    return optimized if optimized.GetNumConformers() > 0 else sampled


def _sample_local_ring_substituent_torsions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    max_combinations: int,
    num_threads: int | None = None,
) -> Chem.Mol:
    seed_pool = _ensure_conformer_pool(mol, target_confs=1, num_threads=num_threads)
    axes = _ring_substituent_torsion_axes(seed_pool, topology)
    if not axes or max_combinations <= 0:
        return _empty_conformer_mol(seed_pool)
    angle_sets = _local_ring_substituent_torsion_angle_sets(
        axes,
        max_combinations=max_combinations,
    )
    sampled = Chem.Mol(seed_pool)
    sampled.RemoveAllConformers()
    seed_confs = tuple(seed_pool.GetConformers())
    for seed_idx, seed_conf in enumerate(seed_confs):
        remaining_slots = max_combinations - sampled.GetNumConformers()
        if remaining_slots <= 0:
            break
        remaining_seeds = len(seed_confs) - seed_idx
        seed_limit = max(1, (remaining_slots + remaining_seeds - 1) // remaining_seeds)
        for angle_set in angle_sets[:seed_limit]:
            conf = Chem.Conformer(seed_conf)
            positions = np.asarray(conf.GetPositions(), dtype=float)
            rotated_positions = positions.copy()
            for axis, angle_degrees in zip(axes, angle_set.offsets, strict=True):
                if abs(angle_degrees) <= 1.0e-8:
                    continue
                rotated_positions = _rotate_positions_about_axis(
                    rotated_positions,
                    atom_indices=axis.rotated_atoms,
                    axis_begin=positions[axis.anchor_atom],
                    axis_end=positions[axis.substituent_atom],
                    angle_degrees=angle_degrees,
                )
            conf.SetPositions(rotated_positions)
            _annotate_conformer(
                conf,
                force_field=_conformer_force_field(seed_conf, "uff"),
                energy=_conformer_energy(seed_conf, default=0.0),
                converged=seed_conf.GetBoolProp("Converged")
                if seed_conf.HasProp("Converged")
                else False,
            )
            _copy_conformer_metadata(seed_conf, conf)
            conf.SetProp("TSGuessRole", "local-ring-substituent-torsion-seed")
            sampled.AddConformer(conf, assignId=True)
            if sampled.GetNumConformers() >= max_combinations:
                return sampled
    return sampled


def _sample_substituent_internal_torsions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    torsion_samples: int,
    max_combinations: int,
    num_threads: int | None = None,
) -> Chem.Mol:
    seed_pool = _ensure_conformer_pool(mol, target_confs=1, num_threads=num_threads)
    axes = _substituent_internal_torsion_axes(seed_pool, topology)
    if not axes or max_combinations <= 0:
        return _empty_conformer_mol(seed_pool)
    angle_sets = _ring_substituent_torsion_angle_sets(
        axes,
        torsion_samples=torsion_samples,
        max_combinations=max_combinations,
    )
    sampled = Chem.Mol(seed_pool)
    sampled.RemoveAllConformers()
    seed_confs = tuple(seed_pool.GetConformers())
    for seed_idx, seed_conf in enumerate(seed_confs):
        remaining_slots = max_combinations - sampled.GetNumConformers()
        if remaining_slots <= 0:
            break
        remaining_seeds = len(seed_confs) - seed_idx
        seed_limit = max(1, (remaining_slots + remaining_seeds - 1) // remaining_seeds)
        for angle_set in angle_sets[:seed_limit]:
            conf = Chem.Conformer(seed_conf)
            positions = np.asarray(conf.GetPositions(), dtype=float)
            rotated_positions = positions.copy()
            for axis, angle_degrees in zip(axes, angle_set.offsets, strict=True):
                if abs(angle_degrees) <= 1.0e-8:
                    continue
                rotated_positions = _rotate_positions_about_axis(
                    rotated_positions,
                    atom_indices=axis.rotated_atoms,
                    axis_begin=positions[axis.anchor_atom],
                    axis_end=positions[axis.substituent_atom],
                    angle_degrees=angle_degrees,
                )
            conf.SetPositions(rotated_positions)
            _annotate_conformer(
                conf,
                force_field=_conformer_force_field(seed_conf, "uff"),
                energy=_conformer_energy(seed_conf, default=0.0),
                converged=seed_conf.GetBoolProp("Converged")
                if seed_conf.HasProp("Converged")
                else False,
            )
            _copy_conformer_metadata(seed_conf, conf)
            conf.SetProp("TSGuessRole", "substituent-internal-torsion-seed")
            sampled.AddConformer(conf, assignId=True)
            if sampled.GetNumConformers() >= max_combinations:
                return sampled
    return sampled


def _local_ring_substituent_torsion_angle_sets(
    axes: Sequence[_RingSubstituentTorsionAxis],
    *,
    max_combinations: int,
) -> tuple[_SubstituentTorsionAngleSet, ...]:
    if not axes or max_combinations <= 0:
        return ()
    angle_sets: list[_SubstituentTorsionAngleSet] = []
    seen: set[tuple[float, ...]] = set()
    zero = tuple(0.0 for _axis in axes)

    def append(offsets: Sequence[float]) -> bool:
        key = _torsion_angle_set_key(offsets)
        if key in seen:
            return False
        seen.add(key)
        angle_sets.append(_SubstituentTorsionAngleSet(tuple(offsets)))
        return len(angle_sets) >= max_combinations

    for offset in (90.0, 60.0, 30.0):
        for first_idx, second_idx in combinations(range(len(axes)), 2):
            for first_offset, second_offset in (
                (offset, offset),
                (offset, -offset),
                (-offset, offset),
                (-offset, -offset),
            ):
                offsets = list(zero)
                offsets[first_idx] = first_offset
                offsets[second_idx] = second_offset
                if append(offsets):
                    return tuple(angle_sets)

    for offset in (90.0, -90.0, 60.0, -60.0, 30.0, -30.0):
        for axis_idx in range(len(axes)):
            offsets = list(zero)
            offsets[axis_idx] = offset
            if append(offsets):
                return tuple(angle_sets)
    return tuple(angle_sets)


def _prioritized_ring_substituent_torsion_angle_sets(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    seed_conf: Chem.Conformer,
    axes: Sequence[_RingSubstituentTorsionAxis],
    *,
    fallback_angle_sets: Sequence[_SubstituentTorsionAngleSet],
    max_combinations: int,
) -> tuple[_SubstituentTorsionAngleSet, ...]:
    if not axes or max_combinations <= 0:
        return ()
    symmetric_angle_sets = _reaction_coordinate_symmetric_torsion_angle_sets(
        mol,
        topology,
        seed_conf,
        axes,
        max_combinations=max_combinations,
    )
    prioritized: list[_SubstituentTorsionAngleSet] = []
    seen: set[tuple[float, ...]] = set()
    for angle_set in (*symmetric_angle_sets, *fallback_angle_sets):
        key = _torsion_angle_set_key(angle_set.offsets)
        if key in seen:
            continue
        seen.add(key)
        prioritized.append(angle_set)
        if len(prioritized) >= max_combinations:
            break
    return tuple(prioritized)


def _ring_substituent_torsion_angle_sets(
    axes: Sequence[_RingSubstituentTorsionAxis],
    *,
    torsion_samples: int,
    max_combinations: int,
) -> tuple[_SubstituentTorsionAngleSet, ...]:
    if not axes or torsion_samples <= 1 or max_combinations <= 0:
        return ()
    offsets = _substituent_torsion_offsets(torsion_samples)
    angle_sets: list[_SubstituentTorsionAngleSet] = []
    zero = tuple(0.0 for _ in axes)
    for axis_idx in range(len(axes)):
        for offset in offsets:
            if abs(offset) <= 1.0e-8:
                continue
            angles = list(zero)
            angles[axis_idx] = offset
            angle_sets.append(_SubstituentTorsionAngleSet(tuple(angles)))
            if len(angle_sets) >= max_combinations:
                return tuple(angle_sets)

    if len(axes) < 2:
        return tuple(angle_sets[:max_combinations])

    for first_idx, second_idx in combinations(range(len(axes)), 2):
        for first_offset in offsets:
            if abs(first_offset) <= 1.0e-8:
                continue
            for second_offset in offsets:
                if abs(second_offset) <= 1.0e-8:
                    continue
                angles = list(zero)
                angles[first_idx] = first_offset
                angles[second_idx] = second_offset
                angle_sets.append(_SubstituentTorsionAngleSet(tuple(angles)))
                if len(angle_sets) >= max_combinations:
                    return tuple(angle_sets)
    return tuple(angle_sets[:max_combinations])


def _reaction_coordinate_symmetric_torsion_angle_sets(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    seed_conf: Chem.Conformer,
    axes: Sequence[_RingSubstituentTorsionAxis],
    *,
    max_combinations: int,
) -> tuple[_SubstituentTorsionAngleSet, ...]:
    if not axes or max_combinations <= 0:
        return ()
    positions = np.asarray(seed_conf.GetPositions(), dtype=float)
    return _reaction_coordinate_internal_substituent_symmetry_angle_sets(
        mol,
        topology,
        positions,
        axes,
        max_combinations=max_combinations,
        symmetry_context=_reaction_coordinate_conformer_symmetry_context(mol, topology),
    )


def _dienophile_substituent_planarity_constraints(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    tolerance: float = _DIENOPHILE_SUBSTITUENT_PLANARITY_TOLERANCE,
    force_constant: float = _DIENOPHILE_SUBSTITUENT_PLANARITY_FORCE_CONSTANT,
) -> tuple[GeometricConstraint, ...]:
    if mol.GetNumConformers() != 1:
        return ()
    quads = _dienophile_substituent_planarity_quads(mol, topology)
    if not quads:
        return ()
    conf = mol.GetConformer(0)
    return tuple(
        GeometricConstraint(
            atoms=quad,
            target=_trans_planar_dihedral_target(_dihedral_deg(conf, quad)),
            tolerance=tolerance,
            force_constant=force_constant,
        )
        for quad in quads
    )


def _dienophile_substituent_planarity_atoms(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[int, int, int, int] | None:
    if len(topology.dienophile_atoms) != 2:
        return None
    if _has_bridged_dienophile_substituent(mol, topology):
        return None
    first_anchor, second_anchor = (int(atom_idx) for atom_idx in topology.dienophile_atoms)
    if mol.GetBondBetweenAtoms(first_anchor, second_anchor) is None:
        return None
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
        return None
    atoms = (int(first_substituent), first_anchor, second_anchor, int(second_substituent))
    if len(set(atoms)) != 4:
        return None
    return atoms


def _dienophile_substituent_planarity_quads(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[tuple[int, int, int, int], ...]:
    central = _dienophile_substituent_planarity_atoms(mol, topology)
    if central is None:
        return ()
    return (central, *_dienophile_substituent_side_planarity_quads(mol, topology))


def _dienophile_substituent_side_planarity_quads(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[tuple[int, int, int, int], ...]:
    central = _dienophile_substituent_planarity_atoms(mol, topology)
    if central is None:
        return ()
    first_substituent, first_anchor, second_anchor, second_substituent = central
    side_quads: list[tuple[int, int, int, int]] = []
    first_pi_atom = _dienophile_planar_substituent_pi_atom(
        mol,
        anchor_atom=first_anchor,
        substituent_atom=first_substituent,
    )
    if first_pi_atom is not None:
        side_quads.append((int(first_pi_atom), first_substituent, first_anchor, second_anchor))
    second_pi_atom = _dienophile_planar_substituent_pi_atom(
        mol,
        anchor_atom=second_anchor,
        substituent_atom=second_substituent,
    )
    if second_pi_atom is not None:
        side_quads.append((first_anchor, second_anchor, second_substituent, int(second_pi_atom)))
    return tuple(side_quads)


def _dienophile_planar_substituent_pi_atom(
    mol: Chem.Mol,
    *,
    anchor_atom: int,
    substituent_atom: int,
) -> int | None:
    substituent = mol.GetAtomWithIdx(int(substituent_atom))
    best_atom: int | None = None
    best_score: tuple[int, int, int, int] | None = None
    for bond in substituent.GetBonds():
        other = bond.GetOtherAtom(substituent)
        other_idx = int(other.GetIdx())
        if other_idx == int(anchor_atom) or other.GetAtomicNum() <= 1:
            continue
        bond_order = float(bond.GetBondTypeAsDouble())
        if bond_order <= 1.1:
            continue
        score = (
            int(other.GetAtomicNum() not in {6}),
            int(round(bond_order * 10.0)),
            int(other.GetAtomicNum()),
            -other_idx,
        )
        if best_score is None or score > best_score:
            best_score = score
            best_atom = other_idx
    return best_atom


def _trans_planar_dihedral_target(dihedral: float) -> float:
    normalized = _normalize_torsion_angle_degrees(dihedral)
    return -180.0 if normalized < 0.0 else 180.0


def _reaction_coordinate_internal_symmetry_error(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology | None,
    conf: Chem.Conformer,
) -> float | None:
    if topology is None:
        return None
    return _reaction_coordinate_internal_symmetry_error_from_positions(
        mol,
        topology,
        np.asarray(conf.GetPositions(), dtype=float),
    )


def _reaction_coordinate_conformer_symmetry_rms(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology | None,
    conf: Chem.Conformer,
    *,
    symmetry_context: _ReactionCoordinateConformerSymmetryContext | None = None,
) -> float | None:
    if topology is None:
        return None
    return _reaction_coordinate_conformer_symmetry_rms_from_positions(
        mol,
        topology,
        np.asarray(conf.GetPositions(), dtype=float),
        symmetry_context=symmetry_context,
    )


def _substituent_torsion_offsets(torsion_samples: int) -> tuple[float, ...]:
    samples = max(1, int(torsion_samples))
    step = 360.0 / float(samples)
    half = samples // 2
    offsets = [0.0]
    for idx in range(1, half + 1):
        offsets.extend((step * idx, -step * idx))
    if samples % 2 == 0:
        offsets = offsets[:-1]
    return tuple(offsets[:samples])


def _substituent_internal_torsion_axes(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[_RingSubstituentTorsionAxis, ...]:
    ring_atoms = tuple(int(atom_idx) for atom_idx in topology.ring_atoms)
    ring_atom_set = set(ring_atoms)
    fragment_anchor_counts = _non_ring_atom_anchor_counts(mol, ring_atoms)
    axes: list[_RingSubstituentTorsionAxis] = []
    seen: set[tuple[int, int, tuple[int, ...]]] = set()
    for bond in mol.GetBonds():
        if not _is_rotatable_ring_substituent_bond(bond):
            continue
        begin = int(bond.GetBeginAtomIdx())
        end = int(bond.GetEndAtomIdx())
        if begin in ring_atom_set or end in ring_atom_set:
            continue
        begin_side = _connected_atoms_without_bond(mol, start_atom=begin, blocked_atom=end)
        end_side = _connected_atoms_without_bond(mol, start_atom=end, blocked_atom=begin)
        begin_has_ring = bool(begin_side & ring_atom_set)
        end_has_ring = bool(end_side & ring_atom_set)
        if begin_has_ring == end_has_ring:
            continue
        if begin_has_ring:
            anchor_atom = begin
            substituent_atom = end
            rotated_atoms = tuple(sorted(end_side))
        else:
            anchor_atom = end
            substituent_atom = begin
            rotated_atoms = tuple(sorted(begin_side))
        if len(rotated_atoms) <= 1:
            continue
        if any(fragment_anchor_counts.get(atom_idx, 1) > 1 for atom_idx in rotated_atoms):
            continue
        key = (int(anchor_atom), int(substituent_atom), rotated_atoms)
        if key in seen:
            continue
        seen.add(key)
        axes.append(
            _RingSubstituentTorsionAxis(
                anchor_atom=int(anchor_atom),
                substituent_atom=int(substituent_atom),
                rotated_atoms=rotated_atoms,
            )
        )
    return tuple(axes)


def _connected_atoms_without_bond(
    mol: Chem.Mol,
    *,
    start_atom: int,
    blocked_atom: int,
) -> set[int]:
    visited: set[int] = set()
    stack = [int(start_atom)]
    blocked_atom = int(blocked_atom)
    while stack:
        atom_idx = int(stack.pop())
        if atom_idx in visited:
            continue
        visited.add(atom_idx)
        for neighbor in mol.GetAtomWithIdx(atom_idx).GetNeighbors():
            neighbor_idx = int(neighbor.GetIdx())
            if atom_idx == int(start_atom) and neighbor_idx == blocked_atom:
                continue
            if neighbor_idx not in visited:
                stack.append(neighbor_idx)
    return visited


def _initialize_ring_info(mol: Chem.Mol) -> None:
    try:
        Chem.FastFindRings(mol)
        return
    except Exception:
        pass
    with contextlib.suppress(Exception):
        Chem.GetSymmSSSR(mol)


def _ensure_conformer_pool(
    mol: Chem.Mol,
    *,
    target_confs: int,
    num_threads: int | None = None,
) -> Chem.Mol:
    ensured = Chem.Mol(mol)
    if ensured.GetNumConformers() > 0:
        return ensured
    return fallback_embed(
        ensured,
        params=DEFAULT_PARAMS,
        target_confs=max(1, target_confs),
        num_threads=num_threads,
    )


def _rdkit_boat_restrained_optimize_keep_unconverged(
    product: Chem.Mol,
    *,
    force_field: Literal["uff", "mmff94"],
    max_steps: int,
    constraints: Sequence[GeometricConstraint],
) -> Chem.Mol:
    optimized = Chem.Mol(product)
    optimized.RemoveAllConformers()
    all_chem = cast(Any, AllChem)
    for input_conf in product.GetConformers():
        candidate = Chem.Mol(product)
        _initialize_ring_info(candidate)
        candidate.RemoveAllConformers()
        candidate.AddConformer(Chem.Conformer(input_conf), assignId=True)
        if force_field == "uff":
            ff = all_chem.UFFGetMoleculeForceField(candidate, confId=0)
        else:
            props = all_chem.MMFFGetMoleculeProperties(candidate)
            ff = (
                all_chem.MMFFGetMoleculeForceField(candidate, props, confId=0)
                if props is not None
                else None
            )
        if ff is None:
            continue
        _add_rdkit_constraints(ff, constraints, force_field)
        ff.Initialize()
        converged = ff.Minimize(maxIts=max_steps) == 0
        conf = Chem.Conformer(candidate.GetConformer(0))
        _copy_conformer_metadata(input_conf, conf)
        conf.SetProp("ForceField", force_field)
        conf.SetDoubleProp("Energy", float(ff.CalcEnergy()))
        conf.SetBoolProp("Converged", bool(converged))
        optimized.AddConformer(conf, assignId=True)
    return optimized
