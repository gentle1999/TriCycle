"""Boat-core bounds, restraints, and product deformation."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping, Sequence
from itertools import combinations
from itertools import product as cartesian_product
from typing import Any, cast

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdMolTransforms
from rdkit.Chem.rdDistGeom import EmbedParameters

from .embedding import DEFAULT_PARAMS, fallback_embed
from .embedding_bounds import build_bridge_bounds
from .force_fields import GeometricConstraint, GFNFFOptimizerName, gfnff_optimize
from .geometry import (
    FourPlusTwoTopology,
    _annotate_conformer,
    _conformer_energy,
    _conformer_force_field,
    _copy_conformer_metadata,
    _ensure_force_field_properties,
    _max_reasonable_bond_length,
    _min_reasonable_bond_length,
)
from .settings import (
    _DEFAULT_BOAT_BOUNDS_TOLERANCE,
    _DEFAULT_BOAT_CORE_EMBED_CONFS,
    _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    _DEFAULT_BOAT_LOCAL_ANGLE_FORCE_CONSTANT,
    _DEFAULT_BOAT_LOCAL_ANGLE_TOLERANCE,
    _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    _DEFAULT_MAX_BOND_ANGLE_DEGREES,
    _DEFAULT_MIN_BOND_ANGLE_DEGREES,
    _DEFAULT_PRECURSOR_AXIAL_BOUNDS_MAX_VARIANTS,
    _DEFAULT_PRECURSOR_AXIAL_BOUNDS_TOLERANCE,
    _DIENOPHILE_SUBSTITUENT_PLANARITY_TOLERANCE,
    ValidForceField,
)
from .stereo import (
    _best_fit_plane_normal,
    _core_nitrogen_handedness_constraints,
    _dihedral_from_positions,
    _labile_core_nitrogens,
    _perpendicular_unit_vector,
    _precursor_stereo_external_substituent_pairs,
    _precursor_stereo_target_allowed_axial_equatorial_label_sets,
    _precursor_stereo_template_label_directions,
    _reaction_ordered_ring_atoms,
    _safe_unit_vector,
    _strict_precursor_stereo_dihedral_targets,
    _template_ring_positions_by_atom,
    _temporary_nitrogen_stereo_variants,
    filter_conformers_by_target_isomer,
)
from .symmetry import (
    _non_ring_fragments_with_ring_anchors,
    _normalize_torsion_angle_degrees,
    _ring_substituent_torsion_axes,
    _RingSubstituentTorsionAxis,
    _rotate_positions_about_axis,
    _substituent_atoms_for_ring_axis,
)
from .torsions import (
    _dienophile_substituent_planarity_atoms,
    _dienophile_substituent_side_planarity_quads,
    _empty_conformer_mol,
    _rdkit_boat_restrained_optimize_keep_unconverged,
)


def _target_length_for_bond(
    target_lengths: Mapping[tuple[int, int], float],
    bond: tuple[int, int],
    fallback: float,
) -> float:
    begin, end = int(bond[0]), int(bond[1])
    return float(target_lengths.get((begin, end), target_lengths.get((end, begin), fallback)))


def _rigid_alignment_parameters(
    moving_positions: np.ndarray,
    target_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if moving_positions.shape != target_positions.shape:
        raise ValueError("Moving and target coordinate arrays must have the same shape.")
    if moving_positions.ndim != 2 or moving_positions.shape[1] != 3:
        raise ValueError("Coordinate arrays must have shape (n_atoms, 3).")
    if moving_positions.shape[0] == 0:
        return (
            np.zeros(3, dtype=float),
            np.zeros(3, dtype=float),
            np.eye(3, dtype=float),
        )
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
    return moving_center, target_center, rotation


def _planarize_dienophile_substituent_positions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
) -> np.ndarray:
    central = _dienophile_substituent_planarity_atoms(mol, topology)
    if central is None:
        return positions
    adjusted = np.asarray(positions, dtype=float).copy()
    ring_atom_set = {int(atom_idx) for atom_idx in topology.ring_atoms}
    _first_substituent, first_anchor, second_anchor, second_substituent = central
    central_angle = _normalize_torsion_angle_degrees(
        _dihedral_from_positions(tuple(adjusted[int(atom_idx)] for atom_idx in central))
    )
    central_target = _trans_planar_dihedral_window_target(central_angle)
    central_rotation = _normalize_torsion_angle_degrees(central_target - central_angle)
    if abs(central_rotation) > 1.0e-8:
        rotated_atoms = _substituent_atoms_for_ring_axis(
            mol,
            ring_atom_set=ring_atom_set,
            substituent_atom=second_substituent,
            anchor_atom=second_anchor,
        )
        adjusted = _rotate_positions_about_axis(
            adjusted,
            atom_indices=rotated_atoms,
            axis_begin=adjusted[int(first_anchor)],
            axis_end=adjusted[int(second_anchor)],
            angle_degrees=central_rotation,
        )

    side_quads = _dienophile_substituent_side_planarity_quads(mol, topology)
    for quad in side_quads:
        axis = _dienophile_side_planarity_axis(mol, topology, quad)
        if axis is None:
            continue
        current = _normalize_torsion_angle_degrees(
            _dihedral_from_positions(tuple(adjusted[int(atom_idx)] for atom_idx in quad))
        )
        target = _trans_planar_dihedral_window_target(current)
        angle_degrees = _normalize_torsion_angle_degrees(target - current)
        if abs(angle_degrees) <= 1.0e-8:
            continue
        rotated_atoms = _substituent_atoms_for_ring_axis(
            mol,
            ring_atom_set=ring_atom_set,
            substituent_atom=axis.substituent_atom,
            anchor_atom=axis.anchor_atom,
        )
        adjusted = _rotate_positions_about_axis(
            adjusted,
            atom_indices=rotated_atoms,
            axis_begin=adjusted[int(axis.anchor_atom)],
            axis_end=adjusted[int(axis.substituent_atom)],
            angle_degrees=angle_degrees,
        )
    return adjusted


def _dienophile_side_planarity_axis(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    quad: tuple[int, int, int, int],
) -> _RingSubstituentTorsionAxis | None:
    for axis in _ring_substituent_torsion_axes(mol, topology):
        axis_atoms = {int(axis.anchor_atom), int(axis.substituent_atom)}
        if axis_atoms == {int(quad[1]), int(quad[2])} or axis_atoms == {
            int(quad[2]),
            int(quad[3]),
        }:
            return axis
    return None


def _trans_planar_dihedral_window_target(
    dihedral: float,
    *,
    tolerance: float = _DIENOPHILE_SUBSTITUENT_PLANARITY_TOLERANCE,
) -> float:
    normalized = _normalize_torsion_angle_degrees(dihedral)
    trans_error = abs(180.0 - abs(normalized))
    if trans_error <= tolerance:
        return normalized
    if normalized < 0.0:
        return -180.0 + tolerance
    return 180.0 - tolerance


def _ensure_single_conformer(
    mol: Chem.Mol,
    *,
    target_confs: int = 1,
    num_threads: int | None = None,
) -> Chem.Mol:
    ensured = Chem.Mol(mol)
    if ensured.GetNumConformers() > 0:
        first_conf = Chem.Conformer(ensured.GetConformer(0))
        ensured.RemoveAllConformers()
        ensured.AddConformer(first_conf, assignId=True)
        return ensured
    embedded = fallback_embed(
        ensured,
        params=DEFAULT_PARAMS,
        target_confs=max(1, target_confs),
        num_threads=num_threads,
    )
    if embedded.GetNumConformers() == 0:
        return embedded
    first_conf = Chem.Conformer(embedded.GetConformer(0))
    embedded.RemoveAllConformers()
    embedded.AddConformer(first_conf, assignId=True)
    return embedded


def _boat_core_constrained_embed_seed_pool(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    *,
    number_of_conformers: int = _DEFAULT_BOAT_CORE_EMBED_CONFS,
    bounds_tolerance: float = _DEFAULT_BOAT_BOUNDS_TOLERANCE,
    precursor_reference: Chem.Mol | None = None,
    num_threads: int | None = None,
) -> Chem.Mol:
    core_seed = _apply_boat_ring_seed_with_positions(mol, topology, ring_positions)
    if core_seed.GetNumConformers() == 0:
        return _empty_conformer_mol(mol)
    embedded = _boat_bounds_embed_seed_pool(
        mol,
        topology,
        ring_positions,
        number_of_conformers=max(1, int(number_of_conformers)),
        bounds_tolerance=bounds_tolerance,
        precursor_reference=precursor_reference,
        num_threads=num_threads,
    )
    if embedded.GetNumConformers() == 0:
        embedded = core_seed

    consistent = filter_conformers_by_target_isomer(embedded, mol)
    if consistent.GetNumConformers() == 0:
        consistent = filter_conformers_by_target_isomer(core_seed, mol)
    if consistent.GetNumConformers() == 0:
        if _labile_core_nitrogens(mol, topology):
            return _empty_conformer_mol(mol)
        consistent = core_seed

    seeded = Chem.Mol(mol)
    seeded.RemoveAllConformers()
    source_conf = mol.GetConformer(0) if mol.GetNumConformers() > 0 else None
    for conf in consistent.GetConformers():
        conf_copy = Chem.Conformer(conf)
        if source_conf is not None:
            _copy_conformer_metadata(source_conf, conf_copy)
            force_field = _conformer_force_field(source_conf, "uff")
            energy = _conformer_energy(source_conf, default=0.0)
        else:
            force_field = "uff"
            energy = 0.0
        _annotate_conformer(conf_copy, force_field=force_field, energy=energy, converged=False)
        conf_copy.SetProp("TSGuessRole", "boat-core-embedded-seed")
        seeded.AddConformer(conf_copy, assignId=True)
    return seeded


def _boat_bounds_embed_seed_pool(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    *,
    number_of_conformers: int,
    bounds_tolerance: float,
    precursor_reference: Chem.Mol | None,
    num_threads: int | None,
) -> Chem.Mol:
    embedded = Chem.Mol(mol)
    embedded.RemoveAllConformers()
    bounds_matrices = _boat_template_bounds_matrices(
        mol,
        topology,
        ring_positions,
        tolerance=bounds_tolerance,
        precursor_reference=precursor_reference,
    )
    for bounds in bounds_matrices:
        params = _copy_embed_params_for_boat_bounds(DEFAULT_PARAMS)
        params.SetBoundsMat(bounds)
        params_any = cast(Any, params)
        params_any.enforceChirality = False
        params_any.ignoreSmoothingFailures = True
        if num_threads is not None:
            params_any.numThreads = max(1, int(num_threads))
        nitrogen = _labile_core_nitrogens(mol, topology)
        variants = _temporary_nitrogen_stereo_variants(
            mol, topology, max(1, int(number_of_conformers)),
        )
        if nitrogen:
            # N tags belong only to proposal copies; original C/N stereo remains
            # the acceptance target. Keep ET, disable K in this local recovery.
            params_any.enforceChirality = True
            params_any.useBasicKnowledge = False
        for candidate, allocated in variants:
            with contextlib.suppress(Exception):
                rdDistGeom.EmbedMultipleConfs(candidate, numConfs=allocated, params=params)
            for conf in candidate.GetConformers():
                copied = Chem.Conformer(conf)
                if nitrogen:
                    copied.SetProp("TemporaryNitrogenStereo", json.dumps({
                        "atom_maps": [mol.GetAtomWithIdx(i).GetAtomMapNum() for i in nitrogen],
                        "tags": [str(candidate.GetAtomWithIdx(i).GetChiralTag()) for i in nitrogen],
                        "allocated_conformers": allocated,
                        "total_conformer_budget": max(1, int(number_of_conformers)),
                    }))
                embedded.AddConformer(copied, assignId=True)
    if embedded.GetNumConformers() == 0 and precursor_reference is not None:
        return _boat_bounds_embed_seed_pool(
            mol,
            topology,
            ring_positions,
            number_of_conformers=number_of_conformers,
            bounds_tolerance=bounds_tolerance,
            precursor_reference=None,
            num_threads=num_threads,
        )
    return embedded


def _copy_embed_params_for_boat_bounds(params: EmbedParameters) -> EmbedParameters:
    copied = EmbedParameters()
    for name in dir(params):
        if name.startswith("_"):
            continue
        with contextlib.suppress(Exception):
            value = getattr(params, name)
            if callable(value):
                continue
            setattr(copied, name, value)
    return copied


def _boat_template_bounds_matrices(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    *,
    tolerance: float,
    precursor_reference: Chem.Mol | None = None,
) -> tuple[np.ndarray, ...]:
    base_bounds = _boat_template_bounds_matrix(
        mol,
        topology,
        ring_positions,
        tolerance=tolerance,
    )
    if precursor_reference is None:
        return (base_bounds,)

    stereo_variants = _precursor_stereo_substituent_position_variants(
        mol,
        topology,
        ring_positions,
        precursor_reference=precursor_reference,
    )
    if not stereo_variants:
        return (base_bounds,)

    matrices: list[np.ndarray] = []
    for substituent_positions in stereo_variants:
        bounds = np.array(base_bounds, dtype=float, copy=True)
        _apply_substituent_position_bounds(
            bounds,
            mol,
            topology,
            ring_positions,
            substituent_positions,
            tolerance=max(float(tolerance), _DEFAULT_PRECURSOR_AXIAL_BOUNDS_TOLERANCE),
        )
        matrices.append(bounds)
    return tuple(matrices)


def _precursor_stereo_substituent_position_variants(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    *,
    precursor_reference: Chem.Mol,
) -> tuple[dict[int, np.ndarray], ...]:
    targets = _strict_precursor_stereo_dihedral_targets(precursor_reference, mol, topology)
    if not targets:
        return ()
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    target_label_requirements: list[
        tuple[tuple[tuple[int, int], ...], tuple[tuple[str, ...], ...]]
    ] = []
    for _precursor_atoms, product_atoms, target in targets:
        external_pairs = _precursor_stereo_external_substituent_pairs(
            mol,
            topology,
            product_atoms,
        )
        if not external_pairs:
            continue
        allowed_label_sets = _precursor_stereo_target_allowed_axial_equatorial_label_sets(
            mol,
            topology,
            product_atoms,
            target=target,
        )
        if not allowed_label_sets:
            continue
        target_label_requirements.append((external_pairs, allowed_label_sets))
        for key in external_pairs:
            if key not in seen:
                seen.add(key)
                pairs.append(key)
    if not pairs:
        return ()

    ring_scale = _template_ring_bond_length(mol, topology)
    template_positions = _template_ring_positions_by_atom(
        mol,
        topology,
        ring_positions,
        ring_scale=ring_scale,
    )
    template_ring_positions = template_positions[list(topology.ring_atoms)]
    template_ring_center = template_ring_positions.mean(axis=0)
    template_ring_normal = _best_fit_plane_normal(template_ring_positions)
    pair_options: list[tuple[tuple[int, int, str, np.ndarray], ...]] = []
    for anchor_atom, substituent_atom in pairs:
        bond_length = _template_substituent_bond_length(
            mol,
            anchor_atom=anchor_atom,
            substituent_atom=substituent_atom,
        )
        anchor_position = template_positions[int(anchor_atom)]
        anchor_vector = anchor_position - template_ring_center
        pair_options.append(
            tuple(
                (anchor_atom, substituent_atom, label, anchor_position + direction * bond_length)
                for label, direction in _precursor_stereo_template_label_directions(
                    template_ring_normal,
                    anchor_vector,
                )
            )
        )

    variants: list[dict[int, np.ndarray]] = []
    seen_variants: set[tuple[tuple[int, tuple[float, float, float]], ...]] = set()
    for option_set in cartesian_product(*pair_options):
        positions_by_atom = {
            int(atom_idx): np.asarray(template_positions[int(atom_idx)], dtype=float)
            for atom_idx in topology.ring_atoms
        }
        labels_by_pair: dict[tuple[int, int], str] = {}
        for anchor_atom, substituent_atom, label, position in option_set:
            labels_by_pair[(int(anchor_atom), int(substituent_atom))] = label
            positions_by_atom[int(substituent_atom)] = np.asarray(position, dtype=float)
        if not all(
            tuple(labels_by_pair[pair] for pair in external_pairs) in allowed_label_sets
            for external_pairs, allowed_label_sets in target_label_requirements
        ):
            continue
        variant_key = cast(
            tuple[tuple[int, tuple[float, float, float]], ...],
            tuple(
                sorted(
                    (
                        substituent_atom,
                        tuple(
                            round(float(value), 4)
                            for value in positions_by_atom[int(substituent_atom)]
                        ),
                    )
                    for _anchor_atom, substituent_atom, _label, _position in option_set
                )
            ),
        )
        if variant_key in seen_variants:
            continue
        seen_variants.add(variant_key)
        variants.append(
            {
                int(substituent_atom): np.asarray(position, dtype=float)
                for _anchor_atom, substituent_atom, _label, position in option_set
            }
        )
        if len(variants) >= _DEFAULT_PRECURSOR_AXIAL_BOUNDS_MAX_VARIANTS:
            break
    return tuple(variants)


def _template_substituent_bond_length(
    mol: Chem.Mol,
    *,
    anchor_atom: int,
    substituent_atom: int,
) -> float:
    if mol.GetNumConformers() > 0:
        conf = mol.GetConformer(0)
        length = float(
            conf.GetAtomPosition(int(anchor_atom)).Distance(
                conf.GetAtomPosition(int(substituent_atom))
            )
        )
        if np.isfinite(length) and length > 0.3:
            return length
    bond = mol.GetBondBetweenAtoms(int(anchor_atom), int(substituent_atom))
    if bond is not None:
        return (_min_reasonable_bond_length(bond) + _max_reasonable_bond_length(bond)) * 0.5
    return 1.5


def _apply_substituent_position_bounds(
    bounds: np.ndarray,
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    substituent_positions: Mapping[int, np.ndarray],
    *,
    tolerance: float,
) -> None:
    ring_scale = _template_ring_bond_length(mol, topology)
    template_positions = _template_ring_positions_by_atom(
        mol,
        topology,
        ring_positions,
        ring_scale=ring_scale,
    )
    for substituent_atom, substituent_position in substituent_positions.items():
        substituent_atom = int(substituent_atom)
        for ring_atom in topology.ring_atoms:
            ring_atom = int(ring_atom)
            target = float(
                np.linalg.norm(
                    np.asarray(substituent_position, dtype=float) - template_positions[ring_atom]
                )
            )
            begin, end = sorted((substituent_atom, ring_atom))
            if mol.GetBondBetweenAtoms(substituent_atom, ring_atom) is not None:
                _narrow_distance_bound_if_consistent(
                    bounds,
                    begin,
                    end,
                    target=target,
                    tolerance=tolerance,
                )
            else:
                _set_distance_bound(
                    bounds,
                    begin,
                    end,
                    target=target,
                    tolerance=tolerance,
                )

    items = tuple(
        sorted(
            (int(atom), np.asarray(pos, dtype=float)) for atom, pos in substituent_positions.items()
        )
    )
    for idx, (first_atom, first_position) in enumerate(items):
        for second_atom, second_position in items[idx + 1 :]:
            begin, end = sorted((first_atom, second_atom))
            target = float(np.linalg.norm(first_position - second_position))
            _set_distance_bound(
                bounds,
                begin,
                end,
                target=target,
                tolerance=tolerance,
            )


def _boat_template_bounds_matrix(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    *,
    tolerance: float,
) -> np.ndarray:
    correction = (build_bridge_bounds(mol, DEFAULT_PARAMS)
                  if _labile_core_nitrogens(mol, topology) else None)
    bounds = (np.array(correction[0], dtype=float, copy=True) if correction is not None
              else np.array(rdDistGeom.GetMoleculeBoundsMatrix(mol), dtype=float, copy=True))
    pair_targets = _boat_template_distance_targets(
        topology,
        ring_positions,
        ring_scale=_template_ring_bond_length(mol, topology),
    )
    bonded_pairs = {
        (min(begin, end), max(begin, end))
        for begin, end in _ring_neighbor_pairs(mol, topology.ring_atoms)
    }
    for begin, end in _ring_restraint_pairs(topology.ring_atoms):
        begin, end = int(begin), int(end)
        key = (min(begin, end), max(begin, end))
        target = _target_length_for_bond(
            pair_targets,
            (begin, end),
            float(bounds[key[0], key[1]]),
        )
        if key in bonded_pairs:
            _narrow_distance_bound_if_consistent(
                bounds,
                key[0],
                key[1],
                target=target,
                tolerance=max(float(tolerance), 0.04 * target),
            )
        else:
            _set_distance_bound(
                bounds,
                key[0],
                key[1],
                target=target,
                tolerance=max(float(tolerance), 0.06 * target),
            )
    return bounds


def _set_distance_bound(
    bounds: np.ndarray,
    begin: int,
    end: int,
    *,
    target: float,
    tolerance: float,
) -> None:
    lower, upper = _distance_bound_interval(target, tolerance)
    default_lower = float(bounds[end, begin])
    default_upper = float(bounds[begin, end])
    merged_lower = max(default_lower, lower)
    merged_upper = min(default_upper, upper)
    if merged_lower <= merged_upper:
        lower, upper = merged_lower, merged_upper
    bounds[end, begin] = lower
    bounds[begin, end] = upper


def _narrow_distance_bound_if_consistent(
    bounds: np.ndarray,
    begin: int,
    end: int,
    *,
    target: float,
    tolerance: float,
) -> None:
    lower, upper = _distance_bound_interval(target, tolerance)
    merged_lower = max(float(bounds[end, begin]), lower)
    merged_upper = min(float(bounds[begin, end]), upper)
    if merged_lower <= merged_upper:
        bounds[end, begin] = merged_lower
        bounds[begin, end] = merged_upper


def _distance_bound_interval(target: float, tolerance: float) -> tuple[float, float]:
    target = float(target)
    tolerance = max(0.0, float(tolerance))
    return max(0.0, target - tolerance), target + tolerance


def _apply_boat_ring_seed_with_positions(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    *,
    ring_scale: float | None = None,
) -> Chem.Mol:
    seeded = _ensure_single_conformer(mol)
    conf = Chem.Conformer(seeded.GetConformer(0))
    ring_atoms = _reaction_ordered_ring_atoms(topology)
    current = np.asarray(conf.GetPositions(), dtype=float)
    center = current[list(ring_atoms)].mean(axis=0)
    scale = (
        float(ring_scale)
        if ring_scale is not None and np.isfinite(ring_scale) and ring_scale > 0.1
        else _mean_ring_bond_length(seeded, topology)
    )
    updated_positions = current.copy()
    ring_displacements: dict[int, np.ndarray] = {}
    for local_idx, atom_idx in enumerate(ring_atoms):
        atom_idx = int(atom_idx)
        target = center + ring_positions[local_idx] * scale
        displacement = target - current[atom_idx]
        updated_positions[atom_idx] = target
        ring_displacements[atom_idx] = displacement
    for fragment_atoms, anchor_atoms in _non_ring_fragments_with_ring_anchors(seeded, ring_atoms):
        transformed = _transform_non_ring_fragment_for_boat_seed(
            seeded,
            topology,
            current_positions=current,
            updated_positions=updated_positions,
            fragment_atoms=fragment_atoms,
            anchor_atoms=anchor_atoms,
        )
        updated_positions[list(fragment_atoms)] = transformed
    conf.SetPositions(updated_positions)
    seeded.RemoveAllConformers()
    _annotate_conformer(conf, force_field="uff", energy=0.0, converged=False)
    conf.SetProp("TSGuessRole", "boat-seed")
    seeded.AddConformer(conf, assignId=True)
    return seeded


def _transform_non_ring_fragment_for_boat_seed(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    current_positions: np.ndarray,
    updated_positions: np.ndarray,
    fragment_atoms: Sequence[int],
    anchor_atoms: Sequence[int],
) -> np.ndarray:
    fragment_indices = tuple(int(atom_idx) for atom_idx in fragment_atoms)
    anchor_indices = tuple(int(atom_idx) for atom_idx in anchor_atoms)
    if not fragment_indices or not anchor_indices:
        return current_positions[list(fragment_indices)]

    if len(anchor_indices) == 1:
        anchor = anchor_indices[0]
        current_basis = _ring_anchor_local_frame(mol, topology, current_positions, anchor)
        updated_basis = _ring_anchor_local_frame(mol, topology, updated_positions, anchor)
        rotation = updated_basis @ current_basis.T
        return (
            updated_positions[anchor]
            + (current_positions[list(fragment_indices)] - current_positions[anchor]) @ rotation.T
        )

    moving_center, target_center, rotation = _rigid_alignment_parameters(
        current_positions[list(anchor_indices)],
        updated_positions[list(anchor_indices)],
    )
    return target_center + (current_positions[list(fragment_indices)] - moving_center) @ rotation.T


def _ring_anchor_local_frame(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    positions: np.ndarray,
    anchor_atom: int,
) -> np.ndarray:
    ring_atom_set = {int(atom_idx) for atom_idx in topology.ring_atoms}
    ring_neighbors = [
        int(neighbor.GetIdx())
        for neighbor in mol.GetAtomWithIdx(int(anchor_atom)).GetNeighbors()
        if int(neighbor.GetIdx()) in ring_atom_set
    ]
    if len(ring_neighbors) >= 2:
        first = positions[ring_neighbors[0]] - positions[anchor_atom]
        second = positions[ring_neighbors[1]] - positions[anchor_atom]
    else:
        ordered_ring = list(_reaction_ordered_ring_atoms(topology))
        anchor_idx = ordered_ring.index(int(anchor_atom))
        first = (
            positions[ordered_ring[(anchor_idx - 1) % len(ordered_ring)]] - positions[anchor_atom]
        )
        second = (
            positions[ordered_ring[(anchor_idx + 1) % len(ordered_ring)]] - positions[anchor_atom]
        )
    return _orthonormal_frame(first, second)


def _orthonormal_frame(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    x_axis = _safe_unit_vector(first)
    second_component = np.asarray(second, dtype=float) - x_axis * float(np.dot(second, x_axis))
    y_axis = _safe_unit_vector(second_component)
    if float(np.linalg.norm(y_axis)) <= 1.0e-8:
        y_axis = _perpendicular_unit_vector(x_axis)
    z_axis = _safe_unit_vector(np.cross(x_axis, y_axis))
    y_axis = _safe_unit_vector(np.cross(z_axis, x_axis))
    return np.vstack((x_axis, y_axis, z_axis)).T


def _boat_template_distance_targets(
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    *,
    ring_scale: float = 1.46,
) -> dict[tuple[int, int], float]:
    ordered_ring_atoms = _reaction_ordered_ring_atoms(topology)
    positions_by_atom = {
        int(atom_idx): ring_positions[local_idx]
        for local_idx, atom_idx in enumerate(ordered_ring_atoms)
    }
    scale = float(ring_scale) if np.isfinite(ring_scale) and ring_scale > 0.1 else 1.46
    return {
        (begin, end): float(
            np.linalg.norm(positions_by_atom[begin] - positions_by_atom[end]) * scale
        )
        for begin, end in _ring_restraint_pairs(topology.ring_atoms)
    }


def _boat_local_substituent_angle_constraints(
    product: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    tolerance: float = _DEFAULT_BOAT_LOCAL_ANGLE_TOLERANCE,
    force_constant: float = _DEFAULT_BOAT_LOCAL_ANGLE_FORCE_CONSTANT,
    max_reference_angle: float = _DEFAULT_MAX_BOND_ANGLE_DEGREES,
) -> tuple[GeometricConstraint, ...]:
    if product.GetNumConformers() == 0:
        return ()
    conf = product.GetConformer(0)
    ring_atom_set = {int(atom_idx) for atom_idx in topology.ring_atoms}
    constraints: list[GeometricConstraint] = []
    for center in topology.ring_atoms:
        center = int(center)
        atom = product.GetAtomWithIdx(center)
        ring_neighbors = [
            int(neighbor.GetIdx())
            for neighbor in atom.GetNeighbors()
            if int(neighbor.GetIdx()) in ring_atom_set
        ]
        external_neighbors = [
            int(neighbor.GetIdx())
            for neighbor in atom.GetNeighbors()
            if int(neighbor.GetIdx()) not in ring_atom_set
        ]
        neighbors = [*ring_neighbors, *external_neighbors]
        for first_idx, first in enumerate(neighbors):
            for second in neighbors[first_idx + 1 :]:
                if first in ring_atom_set and second in ring_atom_set:
                    continue
                target = float(rdMolTransforms.GetAngleDeg(conf, first, center, second))
                if not np.isfinite(target):
                    continue
                if target <= _DEFAULT_MIN_BOND_ANGLE_DEGREES or target >= max_reference_angle:
                    continue
                constraints.append(
                    GeometricConstraint(
                        atoms=(first, center, second),
                        target=target,
                        tolerance=tolerance,
                        force_constant=force_constant,
                    )
                )
    return tuple(constraints)


def _mean_ring_bond_length(mol: Chem.Mol, topology: FourPlusTwoTopology) -> float:
    lengths = []
    conf = mol.GetConformer(0)
    for begin, end in _ring_neighbor_pairs(mol, topology.ring_atoms):
        lengths.append(float(conf.GetAtomPosition(begin).Distance(conf.GetAtomPosition(end))))
    finite_lengths = [length for length in lengths if np.isfinite(length) and length > 0.1]
    if not finite_lengths:
        return 1.5
    return float(sum(finite_lengths) / len(finite_lengths))


def _template_ring_bond_length(mol: Chem.Mol, topology: FourPlusTwoTopology) -> float:
    if mol.GetNumConformers() > 0:
        with contextlib.suppress(Exception):
            scale = _mean_ring_bond_length(mol, topology)
            if np.isfinite(scale) and scale > 0.1:
                return scale
    lengths: list[float] = []
    periodic_table = Chem.GetPeriodicTable()
    for begin, end in _ring_neighbor_pairs(mol, topology.ring_atoms):
        begin_atom = mol.GetAtomWithIdx(int(begin))
        end_atom = mol.GetAtomWithIdx(int(end))
        lengths.append(
            float(
                periodic_table.GetRcovalent(begin_atom.GetAtomicNum())
                + periodic_table.GetRcovalent(end_atom.GetAtomicNum())
            )
        )
    finite_lengths = [length for length in lengths if np.isfinite(length) and length > 0.1]
    if not finite_lengths:
        return 1.5
    return float(sum(finite_lengths) / len(finite_lengths))


def _boat_restrained_optimize(
    product: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    force_field: ValidForceField,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName = "bfgs",
    distance_tolerance: float,
    force_constant: float,
    dihedral_tolerance: float = _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    dihedral_force_constant: float = _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    max_zero_dihedral_abs: float = _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    extra_dihedral_constraints: Sequence[GeometricConstraint] = (),
    ring_positions: np.ndarray | None = None,
) -> Chem.Mol:
    if product.GetNumConformers() == 0:
        raise ValueError("Product molecule must contain a conformer for restrained optimization.")
    positions = np.asarray(product.GetConformer(0).GetPositions(), dtype=float)
    ring_bond_pairs = _ring_neighbor_pairs(product, topology.ring_atoms)
    if ring_positions is not None:
        template_distance_targets = _boat_template_distance_targets(
            topology,
            ring_positions,
            ring_scale=_template_ring_bond_length(product, topology),
        )
        distance_targets = {
            (begin, end): _target_length_for_bond(
                template_distance_targets,
                (begin, end),
                float(np.linalg.norm(positions[begin] - positions[end])),
            )
            for begin, end in _ring_restraint_pairs(topology.ring_atoms)
        }
    else:
        distance_targets = {
            (begin, end): float(np.linalg.norm(positions[begin] - positions[end]))
            for begin, end in ring_bond_pairs
        }
    distance_constraints = [
        GeometricConstraint(
            atoms=(begin, end),
            target=target,
            tolerance=distance_tolerance,
            force_constant=force_constant,
        )
        for (begin, end), target in distance_targets.items()
    ]
    zero_dihedral_quads = _boat_zero_dihedral_quads(topology)
    zero_dihedral_tolerance = (
        min(dihedral_tolerance, max(1.0, max_zero_dihedral_abs * 0.5))
        if max_zero_dihedral_abs > 0.0
        else dihedral_tolerance
    )
    dihedral_constraints = [
        GeometricConstraint(
            atoms=atoms,
            target=0.0,
            tolerance=zero_dihedral_tolerance,
            force_constant=dihedral_force_constant,
        )
        for atoms in zero_dihedral_quads
    ]
    local_angle_constraints = _boat_local_substituent_angle_constraints(product, topology)
    constraints = [
        *distance_constraints,
        *dihedral_constraints,
        *local_angle_constraints,
        *_core_nitrogen_handedness_constraints(
            product, topology, tolerance=dihedral_tolerance,
            force_constant=dihedral_force_constant,
        ),
        *extra_dihedral_constraints,
    ]
    try:
        if force_field == "uff" or force_field == "mmff94":
            optimized = _rdkit_boat_restrained_optimize_keep_unconverged(
                product,
                force_field=force_field,
                max_steps=max_steps,
                constraints=constraints,
            )
        else:
            optimized = _gfnff_boat_restrained_optimize_keep_unconverged(
                product,
                max_steps=max_steps,
                fmax=fmax,
                gfnff_optimizer=gfnff_optimizer,
                constraints=constraints,
            )
        if optimized.GetNumConformers() > 0:
            return optimized
        return _ensure_force_field_properties(
            product,
            force_field=force_field,
            converged=False,
            overwrite_converged=True,
        )
    except Exception:
        return _ensure_force_field_properties(
            product,
            force_field=force_field,
            converged=False,
            overwrite_converged=True,
        )


def _gfnff_boat_restrained_optimize_keep_unconverged(
    product: Chem.Mol,
    *,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName,
    constraints: Sequence[GeometricConstraint],
) -> Chem.Mol:
    optimized = Chem.Mol(product)
    optimized.RemoveAllConformers()
    for input_conf in product.GetConformers():
        candidate = Chem.Mol(product)
        candidate.RemoveAllConformers()
        candidate.AddConformer(Chem.Conformer(input_conf), assignId=True)
        result = gfnff_optimize(
            candidate,
            conf_idx=0,
            fmax=fmax,
            max_steps=max_steps,
            optimizer=gfnff_optimizer,
            constraints=constraints,
        )
        candidate.RemoveAllConformers()
        result.attach_conformer(candidate)
        conf = Chem.Conformer(candidate.GetConformer(0))
        _copy_conformer_metadata(input_conf, conf)
        conf.SetDoubleProp("Energy", float(result.energy))
        conf.SetProp("ForceField", "gfnff")
        conf.SetBoolProp("Converged", bool(result.converged))
        optimized.AddConformer(conf, assignId=True)
    return optimized


def _ring_neighbor_pairs(
    mol: Chem.Mol,
    ring_atoms: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    pairs = []
    for begin, end in combinations(ring_atoms, 2):
        if mol.GetBondBetweenAtoms(int(begin), int(end)) is not None:
            pairs.append((int(begin), int(end)))
    return tuple(pairs)


def _ring_restraint_pairs(ring_atoms: Sequence[int]) -> tuple[tuple[int, int], ...]:
    return tuple((int(begin), int(end)) for begin, end in combinations(ring_atoms, 2))


def _boat_zero_dihedral_quads(
    topology: FourPlusTwoTopology,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    diene_atoms = tuple(int(atom_idx) for atom_idx in topology.diene_atoms)
    dienophile_atoms = tuple(int(atom_idx) for atom_idx in topology.dienophile_atoms)
    return (
        (diene_atoms[0], diene_atoms[1], diene_atoms[2], diene_atoms[3]),
        (diene_atoms[3], dienophile_atoms[1], dienophile_atoms[0], diene_atoms[0]),
    )
