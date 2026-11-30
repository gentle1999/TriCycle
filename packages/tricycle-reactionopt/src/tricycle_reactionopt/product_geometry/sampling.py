"""Constrained product conformer generation and candidate selection."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from rdkit import Chem

from .boat import (
    _apply_boat_ring_seed_with_positions,
    _boat_core_constrained_embed_seed_pool,
    _boat_restrained_optimize,
    _boat_zero_dihedral_quads,
    _planarize_dienophile_substituent_positions,
    _rigid_alignment_parameters,
    _target_length_for_bond,
)
from .contracts import ReactionPathContext
from .embedding import DEFAULT_PARAMS, constrained_embed
from .force_fields import (
    GeometricConstraint,
    GFNFFOptimizerName,
    force_field_optimize,
)
from .geometry import (
    FourPlusTwoTopology,
    _annotate_conformer,
    _atom_vdw_radius,
    _conformer_energy,
    _conformer_force_field,
    _copy_conformer_metadata,
    _ensure_force_field_properties,
    _has_nonbonded_clash,
    _has_valid_bond_geometry,
    _max_reasonable_bond_length,
    _min_reasonable_bond_length,
    _unit_vector,
    detect_4plus2_topology,
)
from .molecules import fixed_atom_order_coordinate_rms, get_mol_valid_confs
from .settings import (
    _DEFAULT_4PLUS2_TS_BOND_LENGTH_OFFSET,
    _DEFAULT_4PLUS2_TS_BOND_LENGTH_SCALE,
    _DEFAULT_BOAT_BOUNDS_TOLERANCE,
    _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    _DEFAULT_BOAT_MAX_DIENE_PLANE_RMS,
    _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    _DEFAULT_BOAT_MIN_DIENOPHILE_PLANE_DISTANCE,
    _DEFAULT_BOAT_MIN_FORMING_NORMAL_DOT,
    _DEFAULT_BOAT_MIN_RING_PLANE_RMS,
    _DEFAULT_BOAT_RDKIT_FALLBACK_MAX_STEPS,
    _DEFAULT_BOND_LENGTH_RATIO_THRESHOLD,
    _DEFAULT_CLASH_DISTANCE_THRESHOLD,
    _DEFAULT_DIRECT_BOAT_MIN_SAMPLING_SEEDS,
    _DEFAULT_DIRECTIONAL_HYDROGEN_ANGLE_THRESHOLD,
    _DEFAULT_MAX_BOND_ANGLE_DEGREES,
    _DEFAULT_MIN_BOND_ANGLE_DEGREES,
    _DEFAULT_MIN_BOND_LENGTH_RATIO_THRESHOLD,
    _DEFAULT_MIN_HYDROGEN_BOND_ANGLE_DEGREES,
    _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
    _DEFAULT_PRECURSOR_REFERENCE_MAX_RMS,
    _DEFAULT_PRODUCT_RMS_PRUNE_SCAN_FACTOR,
    _DEFAULT_PRODUCT_RMS_THRESHOLD,
    _DEFAULT_SUBSTITUENT_TORSION_MAX_COMBINATIONS,
    _DEFAULT_SUBSTITUENT_TORSION_OPT_FMAX,
    _DEFAULT_SUBSTITUENT_TORSION_OPT_MAX_STEPS,
    _DEFAULT_SUBSTITUENT_TORSION_SAMPLES,
    _PRODUCT_CLEANUP_PRIORITY_PROP,
    _REACTION_COORDINATE_CONFORMER_SYMMETRY_MAX_RMS,
    _REACTION_COORDINATE_INTERNAL_SYMMETRY_MAX_ERROR,
    ElementPair,
    ValidForceField,
)
from .stereo import (
    _best_fit_plane_normal,
    _boat_ring_target_variants,
    _dihedral_abs_from_zero_deg,
    _dihedral_deg,
    _DihedralConstraintVariant,
    _precursor_stereo_dihedral_constraint_variants,
    _product_matches_precursor_axial_equatorial_signature,
    _safe_unit_vector,
    _strict_precursor_stereo_dihedral_targets,
    filter_conformers_by_target_isomer,
)
from .symmetry import (
    _directional_hydrogen_indices,
    _is_reaction_coordinate_symmetric_seed,
    _reaction_coordinate_conformer_symmetry_context,
    _reaction_coordinate_symmetric_seed_torsion_constraints,
    _symmetrize_reaction_coordinate_internal_substituent_positions,
)
from .torsions import (
    _bonded_or_angle_pairs,
    _conformer_sampling_priority,
    _dienophile_substituent_planarity_constraints,
    _empty_conformer_mol,
    _ensure_conformer_pool,
    _optimize_substituent_torsion_seed_pool,
    _product_embedding_frozen_atoms,
    _reaction_coordinate_conformer_symmetry_rms,
    _reaction_coordinate_internal_symmetry_error,
    _sample_and_optimize_substituent_internal_torsions,
    _sample_local_ring_substituent_torsions,
    _sample_ring_substituent_torsions,
    _sort_conformers_by_sampling_priority,
    filter_conformers_by_valid_geometry,
)


@dataclass(frozen=True)
class _BoatSamplingCandidateSelection:
    candidates: Chem.Mol
    strict_candidates: Chem.Mol
    product_boat_consistent: Chem.Mol
    product_boat_candidates: Chem.Mol
    used_direct_fallback: bool = False
    used_product_boat_fallback: bool = False
    relaxed_precursor_ae: bool = False


@dataclass(frozen=True)
class _BoatSamplingSeedSelection:
    boat_seed: Chem.Mol
    boat_consistent: Chem.Mol
    selection: _BoatSamplingCandidateSelection
    precursor_bounds_seed: Chem.Mol | None = None
    precursor_bounds_consistent: Chem.Mol | None = None
    precursor_bounds_selection: _BoatSamplingCandidateSelection | None = None


def _filter_product_pool_by_precursor_stereo_signature(
    product_pool: Chem.Mol,
    context: ReactionPathContext,
    topology: FourPlusTwoTopology,
    *,
    precursor_reference_pool: Chem.Mol | None = None,
    reference_rms_atom_map: Sequence[tuple[int, int]] = (),
    reference_rms_atoms: tuple[int, ...] = (),
    force_field: ValidForceField,
    energy: float = 0.0,
    reactant_bond_distance_buffer: float = 1.65,
    precursor_reference_max_rms: float | None = _DEFAULT_PRECURSOR_REFERENCE_MAX_RMS,
    precursor_axial_equatorial_margin: float = _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
) -> Chem.Mol:
    del (
        precursor_reference_pool,
        reference_rms_atom_map,
        reference_rms_atoms,
        force_field,
        energy,
        reactant_bond_distance_buffer,
        precursor_reference_max_rms,
    )
    product_mols = tuple(get_mol_valid_confs(product_pool))
    filtered = Chem.Mol(product_pool)
    filtered.RemoveAllConformers()
    for product_mol in product_mols:
        if not _product_matches_precursor_axial_equatorial_signature(
            product_mol,
            context,
            topology,
            margin=precursor_axial_equatorial_margin,
        ):
            continue
        conf = Chem.Conformer(product_mol.GetConformer(0))
        conf.SetBoolProp("PrecursorAxialEquatorialStereoConsistent", True)
        filtered.AddConformer(conf, assignId=True)
    return filtered


def _build_product_boat_seed_pool(
    product_pool: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> Chem.Mol:
    seeded = _empty_conformer_mol(product_pool)
    for product in get_mol_valid_confs(product_pool):
        for boat_seed in _boat_ring_seed_variants(product, topology):
            if boat_seed.GetNumConformers() == 0:
                continue
            seeded.AddConformer(Chem.Conformer(boat_seed.GetConformer(0)), assignId=True)
    return seeded


def _single_conformer_has_valid_path_geometry(
    mol: Chem.Mol,
    *,
    excluded_bond_pairs: Sequence[tuple[int, int]],
    check_nonbonded_clash: bool,
    min_clash_vdw_ratio: float,
) -> bool:
    if mol.GetNumConformers() != 1:
        return False
    conf = mol.GetConformer(0)
    excluded_pairs: set[tuple[int, int]] = {
        (min(int(begin), int(end)), max(int(begin), int(end))) for begin, end in excluded_bond_pairs
    }
    if not _has_valid_bond_geometry(
        mol,
        conf,
        max_length_ratio=_DEFAULT_BOND_LENGTH_RATIO_THRESHOLD,
        min_length_ratio=_DEFAULT_MIN_BOND_LENGTH_RATIO_THRESHOLD,
        min_angle_degrees=_DEFAULT_MIN_BOND_ANGLE_DEGREES,
        min_hydrogen_angle_degrees=_DEFAULT_MIN_HYDROGEN_BOND_ANGLE_DEGREES,
        max_angle_degrees=_DEFAULT_MAX_BOND_ANGLE_DEGREES,
        excluded_bond_pairs=excluded_pairs,
    ):
        return False
    return not (
        check_nonbonded_clash
        and _has_nonbonded_clash(
            mol,
            conf,
            excluded_pairs=_bonded_or_angle_pairs(mol),
            min_vdw_ratio=min_clash_vdw_ratio,
            min_distance=_DEFAULT_CLASH_DISTANCE_THRESHOLD,
        )
    )


def _single_conformer_path_geometry_penalty(
    mol: Chem.Mol,
    *,
    excluded_bond_pairs: Sequence[tuple[int, int]],
    check_nonbonded_clash: bool,
    min_clash_vdw_ratio: float,
) -> float:
    if mol.GetNumConformers() != 1:
        return float("inf")
    conf = mol.GetConformer(0)
    excluded_pairs: set[tuple[int, int]] = {
        (min(int(begin), int(end)), max(int(begin), int(end))) for begin, end in excluded_bond_pairs
    }
    penalty = _bond_geometry_penalty(
        mol,
        conf,
        max_length_ratio=_DEFAULT_BOND_LENGTH_RATIO_THRESHOLD,
        min_length_ratio=_DEFAULT_MIN_BOND_LENGTH_RATIO_THRESHOLD,
        min_angle_degrees=_DEFAULT_MIN_BOND_ANGLE_DEGREES,
        min_hydrogen_angle_degrees=_DEFAULT_MIN_HYDROGEN_BOND_ANGLE_DEGREES,
        max_angle_degrees=_DEFAULT_MAX_BOND_ANGLE_DEGREES,
        excluded_bond_pairs=excluded_pairs,
    )
    if check_nonbonded_clash:
        penalty += _nonbonded_clash_penalty(
            mol,
            conf,
            excluded_pairs=_bonded_or_angle_pairs(mol),
            min_vdw_ratio=min_clash_vdw_ratio,
            min_distance=_DEFAULT_CLASH_DISTANCE_THRESHOLD,
        )
    return penalty


def _heavy_atom_rms_indices(mol: Chem.Mol) -> tuple[int, ...]:
    heavy_atoms = tuple(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    if heavy_atoms:
        return heavy_atoms
    return tuple(range(mol.GetNumAtoms()))


def _directional_hydrogen_max_angle_degrees(
    mol: Chem.Mol,
    probe_positions: np.ndarray,
    reference_positions: np.ndarray,
    *,
    alignment_atom_indices: Sequence[int],
) -> float:
    directional_hydrogens = _directional_hydrogen_indices(mol)
    if not directional_hydrogens:
        return 0.0

    aligned_probe_positions = _align_positions_by_atom_indices(
        probe_positions,
        reference_positions,
        atom_indices=alignment_atom_indices,
    )
    max_angle = 0.0
    for hydrogen_idx in directional_hydrogens:
        hydrogen = mol.GetAtomWithIdx(hydrogen_idx)
        if hydrogen.GetDegree() != 1:
            continue
        parent_idx = hydrogen.GetNeighbors()[0].GetIdx()
        probe_vector = _safe_unit_vector(
            aligned_probe_positions[hydrogen_idx] - aligned_probe_positions[parent_idx]
        )
        reference_vector = _safe_unit_vector(
            reference_positions[hydrogen_idx] - reference_positions[parent_idx]
        )
        if not np.any(probe_vector) or not np.any(reference_vector):
            continue
        cosine = float(np.clip(np.dot(probe_vector, reference_vector), -1.0, 1.0))
        angle = float(np.degrees(np.arccos(cosine)))
        max_angle = max(max_angle, angle)
    return max_angle


def _align_positions_by_atom_indices(
    probe_positions: np.ndarray,
    reference_positions: np.ndarray,
    *,
    atom_indices: Sequence[int],
) -> np.ndarray:
    moving_center, target_center, rotation = _rigid_alignment_parameters(
        probe_positions[list(atom_indices)],
        reference_positions[list(atom_indices)],
    )
    return (probe_positions - moving_center) @ rotation + target_center


def build_4plus2_product_conformers(
    context: ReactionPathContext,
    topology: FourPlusTwoTopology,
    *,
    force_field: ValidForceField,
    product_cleanup_force_field: ValidForceField | None = None,
    target_confs: int,
    num_threads: int,
    max_steps: int,
    fmax: float,
    max_confs: int,
    gfnff_optimizer: GFNFFOptimizerName = "bfgs",
    boat_distance_tolerance: float = 0.05,
    boat_force_constant: float = 50.0,
    boat_dihedral_tolerance: float = _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    boat_dihedral_force_constant: float = _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    boat_min_ring_plane_rms: float = _DEFAULT_BOAT_MIN_RING_PLANE_RMS,
    boat_min_dienophile_plane_distance: float = _DEFAULT_BOAT_MIN_DIENOPHILE_PLANE_DISTANCE,
    boat_max_diene_plane_rms: float = _DEFAULT_BOAT_MAX_DIENE_PLANE_RMS,
    boat_max_zero_dihedral_abs: float = _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    boat_min_forming_normal_dot: float = _DEFAULT_BOAT_MIN_FORMING_NORMAL_DOT,
    substituent_torsion_samples: int = _DEFAULT_SUBSTITUENT_TORSION_SAMPLES,
    substituent_torsion_max_combinations: int = _DEFAULT_SUBSTITUENT_TORSION_MAX_COMBINATIONS,
    substituent_torsion_opt_max_steps: int = _DEFAULT_SUBSTITUENT_TORSION_OPT_MAX_STEPS,
    substituent_torsion_opt_fmax: float = _DEFAULT_SUBSTITUENT_TORSION_OPT_FMAX,
    precursor_reference_max_rms: float | None = _DEFAULT_PRECURSOR_REFERENCE_MAX_RMS,
    precursor_axial_equatorial_margin: float = _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
    precursor_reference_pool: Chem.Mol | None = None,
    reference_rms_atom_map: Sequence[tuple[int, int]] | None = None,
    reference_rms_atoms: tuple[int, ...] | None = None,
    product_rms_threshold: float = _DEFAULT_PRODUCT_RMS_THRESHOLD,
    directional_hydrogen_angle_threshold: float = _DEFAULT_DIRECTIONAL_HYDROGEN_ANGLE_THRESHOLD,
    apply_dienophile_planarity_constraints: bool = False,
) -> Chem.Mol:
    del (
        precursor_reference_max_rms,
        precursor_reference_pool,
        reference_rms_atom_map,
        reference_rms_atoms,
    )
    cleanup_force_field = _resolved_product_cleanup_force_field(product_cleanup_force_field)

    def filter_by_precursor_stereo_signature(product_pool: Chem.Mol) -> Chem.Mol:
        if product_pool.GetNumConformers() == 0:
            return product_pool
        return _filter_product_pool_by_precursor_stereo_signature(
            product_pool,
            context,
            topology,
            force_field=force_field,
            energy=0.0,
            precursor_axial_equatorial_margin=precursor_axial_equatorial_margin,
        )

    initial_product_pool = _ensure_conformer_pool(
        context.products_seed,
        target_confs=target_confs,
        num_threads=num_threads,
    )
    if initial_product_pool.GetNumConformers() == 0:
        attempts = (
            initial_product_pool.GetProp("EmbeddingAttempts")
            if initial_product_pool.HasProp("EmbeddingAttempts") else "unavailable"
        )
        raise ValueError(
            "No initial product conformer survived embedding/stereochemistry checks; "
            f"attempts={attempts}"
        )
    product_boat_seed_pool = _build_product_boat_seed_pool(initial_product_pool, topology)
    sampling_seed_target = _product_sampling_seed_target(target_confs, max_confs)
    direct_boat_sampling_candidates = _boat_like_precursor_preserving_product_candidates(
        product_boat_seed_pool,
        context,
        topology,
        filter_by_precursor_stereo_signature=filter_by_precursor_stereo_signature,
        boat_min_ring_plane_rms=boat_min_ring_plane_rms,
        boat_min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
        boat_max_diene_plane_rms=boat_max_diene_plane_rms,
        boat_max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
        boat_min_forming_normal_dot=boat_min_forming_normal_dot,
    )
    direct_boat_sampling_seed = _select_product_candidates_for_path_guess(
        direct_boat_sampling_candidates,
        max_confs=sampling_seed_target,
        rms_threshold=product_rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
        topology=topology,
    )
    precursor_stereo_constraint_variants = _precursor_stereo_dihedral_constraint_variants(
        context,
        context.products_seed,
        topology=topology,
    )
    boat_input_product_pool = initial_product_pool
    if _has_enough_direct_boat_sampling_seeds(
        direct_boat_sampling_seed,
        sampling_seed_target=sampling_seed_target,
    ):
        boat_seed = _empty_conformer_mol(context.products_seed)
        boat_sampling_candidates = direct_boat_sampling_candidates
        sampling_seed = direct_boat_sampling_seed
    else:
        boat_seed = restrain_product_pool_to_boat_geometry(
            boat_input_product_pool,
            topology,
            force_field=force_field,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            distance_tolerance=boat_distance_tolerance,
            force_constant=boat_force_constant,
            dihedral_tolerance=boat_dihedral_tolerance,
            dihedral_force_constant=boat_dihedral_force_constant,
            max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            precursor_reference=context.reactants_stereo_reference,
            num_threads=num_threads,
        )
        if boat_seed.GetNumConformers() == 0 and len(precursor_stereo_constraint_variants) > 0:
            boat_seed = restrain_product_pool_to_boat_geometry(
                boat_input_product_pool,
                topology,
                force_field=force_field,
                max_steps=max_steps,
                fmax=fmax,
                gfnff_optimizer=gfnff_optimizer,
                distance_tolerance=boat_distance_tolerance,
                force_constant=boat_force_constant,
                dihedral_tolerance=boat_dihedral_tolerance,
                dihedral_force_constant=boat_dihedral_force_constant,
                max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
                num_threads=num_threads,
            )
        seed_selection = _select_boat_sampling_seed_with_precursor_bounds_retry(
            boat_seed=boat_seed,
            boat_input_product_pool=boat_input_product_pool,
            context=context,
            topology=topology,
            direct_boat_sampling_candidates=direct_boat_sampling_candidates,
            product_boat_seed_pool=product_boat_seed_pool,
            filter_by_precursor_stereo_signature=filter_by_precursor_stereo_signature,
            precursor_stereo_constraint_variants=precursor_stereo_constraint_variants,
            force_field=force_field,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            boat_distance_tolerance=boat_distance_tolerance,
            boat_force_constant=boat_force_constant,
            boat_dihedral_tolerance=boat_dihedral_tolerance,
            boat_dihedral_force_constant=boat_dihedral_force_constant,
            boat_max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            num_threads=num_threads,
        )
        boat_seed = seed_selection.boat_seed
        boat_sampling_candidates = seed_selection.selection.candidates
        sampling_seed = _select_product_candidates_for_path_guess(
            boat_sampling_candidates,
            max_confs=sampling_seed_target,
            rms_threshold=product_rms_threshold,
            directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
            topology=topology,
        )
    sampled = _empty_conformer_mol(context.products_seed)
    if sampling_seed.GetNumConformers() > 0:
        sampled = fixed_core_product_sampling_with_constrained_embedding(
            sampling_seed,
            topology,
            number_of_conformers=max(target_confs, max_confs),
            num_threads=num_threads,
            substituent_torsion_samples=substituent_torsion_samples,
            substituent_torsion_max_combinations=substituent_torsion_max_combinations,
            substituent_torsion_opt_max_steps=substituent_torsion_opt_max_steps,
            substituent_torsion_opt_fmax=substituent_torsion_opt_fmax,
            apply_dienophile_planarity_constraints=apply_dienophile_planarity_constraints,
        )

    candidate_pool = _merge_conformer_pools(
        boat_input_product_pool,
        product_boat_seed_pool,
        boat_seed,
        sampled,
    )
    valid_pool = filter_conformers_by_valid_geometry(candidate_pool)
    consistent = filter_conformers_by_target_isomer(valid_pool, context.products)
    if consistent.GetNumConformers() == 0:
        return consistent
    precursor_consistent = filter_by_precursor_stereo_signature(consistent)
    if precursor_consistent.GetNumConformers() == 0 and sampling_seed.GetNumConformers() > 0:
        embedded_fallback = constrained_embed(
            sampling_seed,
            _product_embedding_frozen_atoms(topology),
            params=DEFAULT_PARAMS,
            number_of_conformers=max(target_confs, max_confs),
            num_threads=num_threads,
            enforce_chirality=False,
            ignore_smoothing_failures=True,
        )
        if embedded_fallback.GetNumConformers() > 0:
            candidate_pool = _merge_conformer_pools(candidate_pool, embedded_fallback)
            valid_pool = filter_conformers_by_valid_geometry(candidate_pool)
            consistent = filter_conformers_by_target_isomer(valid_pool, context.products)
            if consistent.GetNumConformers() == 0:
                return consistent
            precursor_consistent = filter_by_precursor_stereo_signature(consistent)
    boat_like = filter_conformers_by_boat_geometry(
        precursor_consistent,
        topology,
        min_ring_plane_rms=boat_min_ring_plane_rms,
        min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
        max_diene_plane_rms=boat_max_diene_plane_rms,
        max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
        min_forming_normal_dot=boat_min_forming_normal_dot,
    )
    if boat_like.GetNumConformers() == 0 and precursor_consistent.GetNumConformers() > 0:
        repaired = _restrained_cleanup_product_candidates(
            precursor_consistent,
            topology,
            force_field=cleanup_force_field,
            num_threads=num_threads,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            boat_distance_tolerance=boat_distance_tolerance,
            boat_force_constant=boat_force_constant,
            boat_dihedral_tolerance=boat_dihedral_tolerance,
            boat_dihedral_force_constant=boat_dihedral_force_constant,
            boat_max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            apply_dienophile_planarity_constraints=apply_dienophile_planarity_constraints,
        )
        repaired_precursor_consistent = filter_by_precursor_stereo_signature(
            filter_conformers_by_target_isomer(
                filter_conformers_by_valid_geometry(repaired),
                context.products,
            )
        )
        boat_like = filter_conformers_by_boat_geometry(
            repaired_precursor_consistent,
            topology,
            min_ring_plane_rms=boat_min_ring_plane_rms,
            min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
            max_diene_plane_rms=boat_max_diene_plane_rms,
            max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            min_forming_normal_dot=boat_min_forming_normal_dot,
        )
    if boat_like.GetNumConformers() == 0:
        fallback_boat_like = filter_conformers_by_boat_geometry(
            filter_by_precursor_stereo_signature(
                filter_conformers_by_target_isomer(
                    filter_conformers_by_valid_geometry(candidate_pool),
                    context.products,
                )
            ),
            topology,
            min_ring_plane_rms=boat_min_ring_plane_rms,
            min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
            max_diene_plane_rms=boat_max_diene_plane_rms,
            max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            min_forming_normal_dot=boat_min_forming_normal_dot,
        )
        if fallback_boat_like.GetNumConformers() == 0:
            seed_restrained = restrain_product_pool_to_boat_geometry(
                boat_input_product_pool,
                topology,
                force_field=force_field,
                max_steps=max_steps,
                fmax=fmax,
                gfnff_optimizer=gfnff_optimizer,
                distance_tolerance=boat_distance_tolerance,
                force_constant=boat_force_constant,
                dihedral_tolerance=boat_dihedral_tolerance,
                dihedral_force_constant=boat_dihedral_force_constant,
                max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
                precursor_reference=context.reactants_stereo_reference,
                num_threads=num_threads,
            )
            if (
                seed_restrained.GetNumConformers() == 0
                and len(precursor_stereo_constraint_variants) > 0
            ):
                seed_restrained = restrain_product_pool_to_boat_geometry(
                    boat_input_product_pool,
                    topology,
                    force_field=force_field,
                    max_steps=max_steps,
                    fmax=fmax,
                    gfnff_optimizer=gfnff_optimizer,
                    distance_tolerance=boat_distance_tolerance,
                    force_constant=boat_force_constant,
                    dihedral_tolerance=boat_dihedral_tolerance,
                    dihedral_force_constant=boat_dihedral_force_constant,
                    max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
                    num_threads=num_threads,
                )
            fallback_boat_like = filter_conformers_by_boat_geometry(
                filter_by_precursor_stereo_signature(
                    filter_conformers_by_target_isomer(
                        filter_conformers_by_valid_geometry(seed_restrained),
                        context.products,
                    )
                ),
                topology,
                min_ring_plane_rms=boat_min_ring_plane_rms,
                min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
                max_diene_plane_rms=boat_max_diene_plane_rms,
                max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
                min_forming_normal_dot=boat_min_forming_normal_dot,
            )
            if (
                fallback_boat_like.GetNumConformers() == 0
                and len(precursor_stereo_constraint_variants) > 0
            ):
                seed_restrained = restrain_product_pool_to_boat_geometry(
                    boat_input_product_pool,
                    topology,
                    force_field=force_field,
                    max_steps=max_steps,
                    fmax=fmax,
                    gfnff_optimizer=gfnff_optimizer,
                    distance_tolerance=boat_distance_tolerance,
                    force_constant=boat_force_constant,
                    dihedral_tolerance=boat_dihedral_tolerance,
                    dihedral_force_constant=boat_dihedral_force_constant,
                    max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
                    precursor_reference=context.reactants_stereo_reference,
                    num_threads=num_threads,
                )
                fallback_boat_like = filter_conformers_by_boat_geometry(
                    filter_by_precursor_stereo_signature(
                        filter_conformers_by_target_isomer(
                            filter_conformers_by_valid_geometry(seed_restrained),
                            context.products,
                        )
                    ),
                    topology,
                    min_ring_plane_rms=boat_min_ring_plane_rms,
                    min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
                    max_diene_plane_rms=boat_max_diene_plane_rms,
                    max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
                    min_forming_normal_dot=boat_min_forming_normal_dot,
                )
        if fallback_boat_like.GetNumConformers() == 0:
            return boat_like
        consistent = _validated_or_repaired_product_candidates(
            fallback_boat_like,
            topology,
            preferred_force_field=cleanup_force_field,
            num_threads=num_threads,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
        )
    else:
        consistent = boat_like
    if consistent.GetNumConformers() == 0:
        return consistent
    target_product_confs = min(target_confs, max_confs)
    selected_preview = _select_product_candidates_for_path_guess(
        consistent,
        max_confs=max_confs,
        rms_threshold=product_rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
        topology=topology,
    )
    if selected_preview.GetNumConformers() < min(target_confs, max_confs):
        locally_sampled = _sample_local_ring_substituent_torsions(
            consistent,
            topology,
            max_combinations=max(substituent_torsion_max_combinations, target_confs * 8),
            num_threads=num_threads,
        )
        internally_sampled = _sample_and_optimize_substituent_internal_torsions(
            consistent,
            topology,
            torsion_samples=substituent_torsion_samples,
            max_combinations=substituent_torsion_max_combinations,
            num_threads=num_threads,
            max_steps=substituent_torsion_opt_max_steps,
            fmax=substituent_torsion_opt_fmax,
            apply_dienophile_planarity_constraints=apply_dienophile_planarity_constraints,
        )
        if locally_sampled.GetNumConformers() > 0 or internally_sampled.GetNumConformers() > 0:
            expanded = _merge_conformer_pools(consistent, locally_sampled, internally_sampled)
            expanded = filter_by_precursor_stereo_signature(
                filter_conformers_by_boat_geometry(
                    filter_conformers_by_target_isomer(
                        filter_conformers_by_valid_geometry(expanded),
                        context.products,
                    ),
                    topology,
                    min_ring_plane_rms=boat_min_ring_plane_rms,
                    min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
                    max_diene_plane_rms=boat_max_diene_plane_rms,
                    max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
                    min_forming_normal_dot=boat_min_forming_normal_dot,
                )
            )
            if expanded.GetNumConformers() > consistent.GetNumConformers():
                consistent = expanded
    consistent = filter_by_precursor_stereo_signature(
        filter_conformers_by_boat_geometry(
            filter_conformers_by_target_isomer(
                filter_conformers_by_valid_geometry(consistent),
                context.products,
            ),
            topology,
            min_ring_plane_rms=boat_min_ring_plane_rms,
            min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
            max_diene_plane_rms=boat_max_diene_plane_rms,
            max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            min_forming_normal_dot=boat_min_forming_normal_dot,
        )
    )
    consistent = _sort_conformers_by_sampling_priority(consistent, topology=topology)
    selected = _select_product_candidates_for_path_guess(
        consistent,
        max_confs=max_confs,
        rms_threshold=product_rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
        topology=topology,
        prefer_stretch_geometry=True,
    )
    selected_before_cleanup = Chem.Mol(selected)

    def final_product_filter(product_candidates: Chem.Mol) -> Chem.Mol:
        product_candidates = _ensure_force_field_properties(
            product_candidates,
            force_field=force_field,
            converged=False,
        )
        filtered = _sort_conformers_by_optional_energy(product_candidates, topology=topology)
        filtered = filter_conformers_by_target_isomer(filtered, context.products)
        filtered = filter_conformers_by_valid_geometry(filtered)
        filtered = filter_conformers_by_boat_geometry(
            filtered,
            topology,
            min_ring_plane_rms=boat_min_ring_plane_rms,
            min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
            max_diene_plane_rms=boat_max_diene_plane_rms,
            max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            min_forming_normal_dot=boat_min_forming_normal_dot,
        )
        filtered = filter_by_precursor_stereo_signature(filtered)
        filtered = _prioritize_reaction_coordinate_internal_symmetric_conformers(
            filtered,
            topology,
        )
        return filtered

    cleanup_constraint_variants = (
        _precursor_stereo_dihedral_window_constraints(
            context,
            selected,
            topology=topology,
        ),
    )
    cleaned_pools: list[Chem.Mol] = []
    raw_fallback = Chem.Mol(selected_before_cleanup)
    _set_product_cleanup_priority(raw_fallback, 1)
    sorted_mol = final_product_filter(raw_fallback)
    for cleanup_priority, cleanup_force_field_candidate in enumerate(
        _product_cleanup_force_field_sequence(product_cleanup_force_field)
    ):
        cleaned = _restrained_cleanup_product_candidates(
            selected,
            topology,
            force_field=cleanup_force_field_candidate,
            num_threads=num_threads,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            boat_distance_tolerance=boat_distance_tolerance,
            boat_force_constant=boat_force_constant,
            boat_dihedral_tolerance=boat_dihedral_tolerance,
            boat_dihedral_force_constant=boat_dihedral_force_constant,
            boat_max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            extra_dihedral_constraint_variants=cleanup_constraint_variants,
            apply_dienophile_planarity_constraints=apply_dienophile_planarity_constraints,
            allow_force_field_fallback=False,
        )
        if cleaned.GetNumConformers() == 0:
            continue
        _set_product_cleanup_priority(
            cleaned,
            0 if cleanup_priority == 0 else cleanup_priority + 1,
        )
        cleaned_pools.append(cleaned)
        sorted_mol = final_product_filter(_merge_conformer_pools(*cleaned_pools, raw_fallback))
        if sorted_mol.GetNumConformers() >= max_confs:
            break
    if sorted_mol.GetNumConformers() < target_product_confs:
        sorted_mol = final_product_filter(_merge_conformer_pools(*cleaned_pools, raw_fallback))
    if sorted_mol.GetNumConformers() == 0:
        return sorted_mol
    sorted_mol = _select_product_candidates_for_path_guess(
        sorted_mol,
        max_confs=max_confs,
        rms_threshold=product_rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
        topology=topology,
        prefer_stretch_geometry=True,
    )

    pruned = Chem.Mol(sorted_mol)
    pruned.RemoveAllConformers()
    for conf in list(sorted_mol.GetConformers())[:max_confs]:
        pruned.AddConformer(Chem.Conformer(conf), assignId=True)
    return pruned


def _select_product_candidates_for_path_guess(
    mol: Chem.Mol,
    *,
    max_confs: int,
    rms_threshold: float = _DEFAULT_PRODUCT_RMS_THRESHOLD,
    directional_hydrogen_angle_threshold: float = _DEFAULT_DIRECTIONAL_HYDROGEN_ANGLE_THRESHOLD,
    topology: FourPlusTwoTopology | None = None,
    prefer_stretch_geometry: bool = False,
) -> Chem.Mol:
    if max_confs < 1:
        raise ValueError("max_confs must be positive.")
    _validate_diversity_pruning_thresholds(
        rms_threshold=rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
    )
    mol = _sort_conformers_by_sampling_priority(mol, topology=topology)
    rms_prune_input = _limit_rms_prune_input_conformers(
        mol,
        max_confs=max_confs,
        scan_factor=_DEFAULT_PRODUCT_RMS_PRUNE_SCAN_FACTOR,
    )
    if prefer_stretch_geometry and topology is not None:
        rms_prune_input = _sort_conformers_by_stretch_projected_path_geometry(
            rms_prune_input,
            topology,
        )
    pruned = (
        _prune_conformers_by_rms_and_directional_hydrogens(
            rms_prune_input,
            rms_threshold=rms_threshold,
            max_confs=max_confs,
            directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
        )
        if rms_threshold > 0.0
        else rms_prune_input
    )
    if pruned.GetNumConformers() == 0:
        return mol
    if pruned.GetNumConformers() <= max_confs:
        return pruned

    selected = Chem.Mol(pruned)
    selected.RemoveAllConformers()
    for conf in list(pruned.GetConformers())[:max_confs]:
        selected.AddConformer(Chem.Conformer(conf), assignId=True)
    return selected


def _prune_conformers_by_rms_and_directional_hydrogens(
    mol: Chem.Mol,
    *,
    rms_threshold: float,
    max_confs: int,
    directional_hydrogen_angle_threshold: float,
) -> Chem.Mol:
    if max_confs < 1:
        raise ValueError("max_confs must be positive.")
    _validate_diversity_pruning_thresholds(
        rms_threshold=rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
    )
    kept: list[Chem.Conformer] = []
    for candidate in mol.GetConformers():
        if all(
            not _conformers_match_by_rms_and_directional_hydrogens(
                mol,
                candidate.GetId(),
                kept_conf.GetId(),
                rms_threshold=rms_threshold,
                directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
            )
            for kept_conf in kept
        ):
            kept.append(candidate)
            if len(kept) >= max_confs:
                break

    pruned = Chem.Mol(mol)
    pruned.RemoveAllConformers()
    for conf in kept:
        pruned.AddConformer(Chem.Conformer(conf), assignId=True)
    return pruned


def _sort_conformers_by_stretch_projected_path_geometry(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> Chem.Mol:
    symmetry_context = _reaction_coordinate_conformer_symmetry_context(mol, topology)
    grouped: dict[
        int, list[tuple[tuple[float, tuple[int, int, float, int], int], Chem.Conformer]]
    ] = {}
    for original_idx, conf in enumerate(mol.GetConformers()):
        single = Chem.Mol(mol)
        single.RemoveAllConformers()
        single.AddConformer(Chem.Conformer(conf), assignId=True)
        score = _stretch_projected_path_geometry_score(single, topology)
        sampling_priority = _conformer_sampling_priority(
            mol,
            conf,
            topology=topology,
            symmetry_context=symmetry_context,
        )
        symmetry_group = int(sampling_priority[0])
        grouped.setdefault(symmetry_group, []).append(
            ((score, sampling_priority, original_idx), conf)
        )
    for group in grouped.values():
        group.sort(key=lambda item: item[0])
    ordered: list[Chem.Conformer] = []
    group_keys = sorted(grouped)
    while True:
        added = False
        for group_key in group_keys:
            group = grouped[group_key]
            if not group:
                continue
            _key, conf = group.pop(0)
            ordered.append(conf)
            added = True
        if not added:
            break

    sorted_mol = Chem.Mol(mol)
    sorted_mol.RemoveAllConformers()
    for conf in ordered:
        sorted_mol.AddConformer(Chem.Conformer(conf), assignId=True)
    return sorted_mol


def _stretch_projected_path_geometry_score(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> float:
    if product_mol.GetNumConformers() != 1:
        return float("inf")
    try:
        ts_mol = stretch_4plus2_forming_bonds(
            product_mol,
            topology,
            force_field=_conformer_force_field(product_mol.GetConformer(0), "uff"),
            energy=_conformer_energy(product_mol.GetConformer(0), default=0.0),
            converged=False,
            role="transition-state-projection",
        )
    except Exception:
        return float("inf")
    if _single_conformer_has_valid_path_geometry(
        ts_mol,
        excluded_bond_pairs=topology.forming_bonds,
        check_nonbonded_clash=True,
        min_clash_vdw_ratio=0.50,
    ):
        return 0.0
    return _single_conformer_path_geometry_penalty(
        ts_mol,
        excluded_bond_pairs=topology.forming_bonds,
        check_nonbonded_clash=True,
        min_clash_vdw_ratio=0.50,
    )


def _conformers_match_by_rms_and_directional_hydrogens(
    mol: Chem.Mol,
    probe_conf_id: int,
    reference_conf_id: int,
    *,
    rms_threshold: float,
    directional_hydrogen_angle_threshold: float,
) -> bool:
    probe_positions = np.asarray(mol.GetConformer(probe_conf_id).GetPositions(), dtype=float)
    reference_positions = np.asarray(
        mol.GetConformer(reference_conf_id).GetPositions(),
        dtype=float,
    )
    return _positions_match_by_rms_and_directional_hydrogens(
        mol,
        probe_positions,
        reference_positions,
        rms_threshold=rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
    )


def _positions_match_by_rms_and_directional_hydrogens(
    mol: Chem.Mol,
    probe_positions: np.ndarray,
    reference_positions: np.ndarray,
    *,
    rms_threshold: float,
    directional_hydrogen_angle_threshold: float,
) -> bool:
    heavy_atom_indices = _heavy_atom_rms_indices(mol)
    heavy_rms = fixed_atom_order_coordinate_rms(
        probe_positions,
        reference_positions,
        atom_indices=heavy_atom_indices,
    )
    if heavy_rms >= rms_threshold:
        return False
    max_directional_hydrogen_angle = _directional_hydrogen_max_angle_degrees(
        mol,
        probe_positions,
        reference_positions,
        alignment_atom_indices=heavy_atom_indices,
    )
    return max_directional_hydrogen_angle <= directional_hydrogen_angle_threshold


def _validate_diversity_pruning_thresholds(
    *,
    rms_threshold: float,
    directional_hydrogen_angle_threshold: float,
) -> None:
    if rms_threshold < 0.0:
        raise ValueError("rms_threshold must be non-negative.")
    if directional_hydrogen_angle_threshold < 0.0:
        raise ValueError("directional_hydrogen_angle_threshold must be non-negative.")


def _limit_rms_prune_input_conformers(
    mol: Chem.Mol,
    *,
    max_confs: int,
    scan_factor: int,
) -> Chem.Mol:
    conformers = list(mol.GetConformers())
    scan_limit = max(int(max_confs), int(max_confs) * max(1, int(scan_factor)))
    if len(conformers) <= scan_limit:
        return mol

    leading_count = min(len(conformers), max(int(max_confs), scan_limit // 2))
    selected_indices = set(range(leading_count))
    remaining_slots = scan_limit - len(selected_indices)
    if remaining_slots > 0:
        tail_start = leading_count
        tail_count = len(conformers) - tail_start
        for offset in range(remaining_slots):
            tail_idx = tail_start + int(offset * tail_count / remaining_slots)
            selected_indices.add(min(len(conformers) - 1, tail_idx))

    limited = Chem.Mol(mol)
    limited.RemoveAllConformers()
    for idx in sorted(selected_indices):
        limited.AddConformer(Chem.Conformer(conformers[idx]), assignId=True)
    return limited


def _product_sampling_seed_target(target_confs: int, max_confs: int) -> int:
    return max(1, min(int(target_confs), int(max_confs)))


def _direct_boat_sampling_seed_threshold(sampling_seed_target: int) -> int:
    target = max(1, int(sampling_seed_target))
    return min(target, max(_DEFAULT_DIRECT_BOAT_MIN_SAMPLING_SEEDS, (target + 1) // 2))


def _has_enough_direct_boat_sampling_seeds(
    sampling_seed: Chem.Mol,
    *,
    sampling_seed_target: int,
) -> bool:
    return sampling_seed.GetNumConformers() >= _direct_boat_sampling_seed_threshold(
        sampling_seed_target
    )


def _boat_like_precursor_preserving_product_candidates(
    product_pool: Chem.Mol,
    context: ReactionPathContext,
    topology: FourPlusTwoTopology,
    *,
    filter_by_precursor_stereo_signature: Callable[[Chem.Mol], Chem.Mol],
    boat_min_ring_plane_rms: float,
    boat_min_dienophile_plane_distance: float,
    boat_max_diene_plane_rms: float,
    boat_max_zero_dihedral_abs: float,
    boat_min_forming_normal_dot: float,
) -> Chem.Mol:
    if product_pool.GetNumConformers() == 0:
        return product_pool
    valid = filter_conformers_by_valid_geometry(product_pool)
    consistent = filter_conformers_by_target_isomer(valid, context.products)
    precursor_consistent = filter_by_precursor_stereo_signature(consistent)
    return filter_conformers_by_boat_geometry(
        precursor_consistent,
        topology,
        min_ring_plane_rms=boat_min_ring_plane_rms,
        min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
        max_diene_plane_rms=boat_max_diene_plane_rms,
        max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
        min_forming_normal_dot=boat_min_forming_normal_dot,
    )


def _select_boat_sampling_candidates(
    *,
    boat_consistent: Chem.Mol,
    direct_boat_sampling_candidates: Chem.Mol,
    product_boat_seed_pool: Chem.Mol,
    product_reference: Chem.Mol,
    filter_by_precursor_stereo_signature: Callable[[Chem.Mol], Chem.Mol],
    allow_relaxed_precursor_ae: bool,
) -> _BoatSamplingCandidateSelection:
    strict_candidates = filter_by_precursor_stereo_signature(boat_consistent)
    empty = _empty_conformer_mol(product_boat_seed_pool)
    if strict_candidates.GetNumConformers() > 0:
        return _BoatSamplingCandidateSelection(
            candidates=strict_candidates,
            strict_candidates=strict_candidates,
            product_boat_consistent=empty,
            product_boat_candidates=empty,
        )
    if direct_boat_sampling_candidates.GetNumConformers() > 0:
        return _BoatSamplingCandidateSelection(
            candidates=direct_boat_sampling_candidates,
            strict_candidates=strict_candidates,
            product_boat_consistent=empty,
            product_boat_candidates=empty,
            used_direct_fallback=True,
        )

    product_boat_consistent = filter_conformers_by_target_isomer(
        product_boat_seed_pool,
        product_reference,
    )
    product_boat_candidates = filter_by_precursor_stereo_signature(product_boat_consistent)
    if product_boat_candidates.GetNumConformers() > 0:
        return _BoatSamplingCandidateSelection(
            candidates=product_boat_candidates,
            strict_candidates=strict_candidates,
            product_boat_consistent=product_boat_consistent,
            product_boat_candidates=product_boat_candidates,
            used_product_boat_fallback=True,
        )
    if allow_relaxed_precursor_ae and boat_consistent.GetNumConformers() > 0:
        return _BoatSamplingCandidateSelection(
            candidates=boat_consistent,
            strict_candidates=strict_candidates,
            product_boat_consistent=product_boat_consistent,
            product_boat_candidates=product_boat_candidates,
            relaxed_precursor_ae=True,
        )
    return _BoatSamplingCandidateSelection(
        candidates=strict_candidates,
        strict_candidates=strict_candidates,
        product_boat_consistent=product_boat_consistent,
        product_boat_candidates=product_boat_candidates,
    )


def _select_boat_sampling_seed_with_precursor_bounds_retry(
    *,
    boat_seed: Chem.Mol,
    boat_input_product_pool: Chem.Mol,
    context: ReactionPathContext,
    topology: FourPlusTwoTopology,
    direct_boat_sampling_candidates: Chem.Mol,
    product_boat_seed_pool: Chem.Mol,
    filter_by_precursor_stereo_signature: Callable[[Chem.Mol], Chem.Mol],
    precursor_stereo_constraint_variants: Sequence[
        Sequence[GeometricConstraint] | _DihedralConstraintVariant
    ],
    force_field: ValidForceField,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName,
    boat_distance_tolerance: float,
    boat_force_constant: float,
    boat_dihedral_tolerance: float,
    boat_dihedral_force_constant: float,
    boat_max_zero_dihedral_abs: float,
    num_threads: int | None,
) -> _BoatSamplingSeedSelection:
    boat_consistent = filter_conformers_by_target_isomer(boat_seed, context.products)
    selection = _select_boat_sampling_candidates(
        boat_consistent=boat_consistent,
        direct_boat_sampling_candidates=direct_boat_sampling_candidates,
        product_boat_seed_pool=product_boat_seed_pool,
        product_reference=context.products,
        filter_by_precursor_stereo_signature=filter_by_precursor_stereo_signature,
        allow_relaxed_precursor_ae=False,
    )
    if selection.candidates.GetNumConformers() > 0:
        return _BoatSamplingSeedSelection(
            boat_seed=boat_seed,
            boat_consistent=boat_consistent,
            selection=selection,
        )

    allow_relaxed_fallback = bool(precursor_stereo_constraint_variants)
    if not allow_relaxed_fallback:
        return _BoatSamplingSeedSelection(
            boat_seed=boat_seed,
            boat_consistent=boat_consistent,
            selection=selection,
        )

    precursor_bounds_seed = restrain_product_pool_to_boat_geometry(
        boat_input_product_pool,
        topology,
        force_field=force_field,
        max_steps=max_steps,
        fmax=fmax,
        gfnff_optimizer=gfnff_optimizer,
        distance_tolerance=boat_distance_tolerance,
        force_constant=boat_force_constant,
        dihedral_tolerance=boat_dihedral_tolerance,
        dihedral_force_constant=boat_dihedral_force_constant,
        max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
        precursor_reference=context.reactants_stereo_reference,
        num_threads=num_threads,
    )
    precursor_bounds_consistent = filter_conformers_by_target_isomer(
        precursor_bounds_seed,
        context.products,
    )
    precursor_bounds_selection = _select_boat_sampling_candidates(
        boat_consistent=precursor_bounds_consistent,
        direct_boat_sampling_candidates=direct_boat_sampling_candidates,
        product_boat_seed_pool=product_boat_seed_pool,
        product_reference=context.products,
        filter_by_precursor_stereo_signature=filter_by_precursor_stereo_signature,
        allow_relaxed_precursor_ae=False,
    )
    if precursor_bounds_selection.candidates.GetNumConformers() > 0:
        return _BoatSamplingSeedSelection(
            boat_seed=precursor_bounds_seed,
            boat_consistent=precursor_bounds_consistent,
            selection=precursor_bounds_selection,
            precursor_bounds_seed=precursor_bounds_seed,
            precursor_bounds_consistent=precursor_bounds_consistent,
            precursor_bounds_selection=precursor_bounds_selection,
        )

    relaxed_seed = boat_seed
    relaxed_consistent = boat_consistent
    if precursor_bounds_consistent.GetNumConformers() > 0:
        relaxed_seed = precursor_bounds_seed
        relaxed_consistent = precursor_bounds_consistent
    relaxed_selection = _select_boat_sampling_candidates(
        boat_consistent=relaxed_consistent,
        direct_boat_sampling_candidates=direct_boat_sampling_candidates,
        product_boat_seed_pool=product_boat_seed_pool,
        product_reference=context.products,
        filter_by_precursor_stereo_signature=filter_by_precursor_stereo_signature,
        allow_relaxed_precursor_ae=True,
    )
    return _BoatSamplingSeedSelection(
        boat_seed=relaxed_seed,
        boat_consistent=relaxed_consistent,
        selection=relaxed_selection,
        precursor_bounds_seed=precursor_bounds_seed,
        precursor_bounds_consistent=precursor_bounds_consistent,
        precursor_bounds_selection=precursor_bounds_selection,
    )


def _sort_conformers_by_optional_energy(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology | None = None,
) -> Chem.Mol:
    confs = list(enumerate(mol.GetConformers()))
    confs.sort(
        key=lambda item: (
            _conformer_sampling_priority(mol, item[1], topology=topology),
            0
            if _is_reaction_coordinate_symmetric_seed(item[1])
            else int(not (item[1].HasProp("Energy") or item[1].HasProp("energy"))),
            0.0
            if _is_reaction_coordinate_symmetric_seed(item[1])
            else _conformer_energy(item[1], default=float("inf")),
            item[0],
        )
    )
    sorted_mol = Chem.Mol(mol)
    sorted_mol.RemoveAllConformers()
    for _, conf in confs:
        sorted_mol.AddConformer(Chem.Conformer(conf), assignId=True)
    return sorted_mol


def _merge_conformer_pools(*mols: Chem.Mol) -> Chem.Mol:
    if not mols:
        raise ValueError("At least one molecule is required to merge conformer pools.")
    merged = Chem.Mol(mols[0])
    merged.RemoveAllConformers()
    for mol in mols:
        for conf in mol.GetConformers():
            merged.AddConformer(Chem.Conformer(conf), assignId=True)
    return merged


def _restrained_cleanup_product_candidates(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    force_field: ValidForceField,
    num_threads: int,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName,
    boat_distance_tolerance: float | None = None,
    boat_force_constant: float | None = None,
    boat_dihedral_tolerance: float = _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    boat_dihedral_force_constant: float = _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    boat_max_zero_dihedral_abs: float = _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    extra_dihedral_constraint_variants: Sequence[
        Sequence[GeometricConstraint] | _DihedralConstraintVariant
    ] = (),
    candidate_acceptor: Callable[[Chem.Mol], bool] | None = None,
    apply_dienophile_planarity_constraints: bool = False,
    allow_force_field_fallback: bool = True,
) -> Chem.Mol:
    if mol.GetNumConformers() == 0:
        return mol
    cleaned = Chem.Mol(mol)
    cleaned.RemoveAllConformers()
    for conf in mol.GetConformers():
        candidate = Chem.Mol(mol)
        candidate.RemoveAllConformers()
        candidate.AddConformer(Chem.Conformer(conf), assignId=True)
        optimized = _restrained_cleanup_single_product_candidate(
            candidate,
            topology,
            preferred_force_field=force_field,
            num_threads=num_threads,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            boat_distance_tolerance=boat_distance_tolerance,
            boat_force_constant=boat_force_constant,
            boat_dihedral_tolerance=boat_dihedral_tolerance,
            boat_dihedral_force_constant=boat_dihedral_force_constant,
            boat_max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            extra_dihedral_constraint_variants=extra_dihedral_constraint_variants,
            candidate_acceptor=candidate_acceptor,
            apply_dienophile_planarity_constraints=apply_dienophile_planarity_constraints,
            allow_force_field_fallback=allow_force_field_fallback,
        )
        valid = filter_conformers_by_valid_geometry(optimized)
        if valid.GetNumConformers() == 0:
            continue
        cleaned.AddConformer(Chem.Conformer(valid.GetConformer(0)), assignId=True)
    return cleaned


def _restrained_cleanup_single_product_candidate(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    preferred_force_field: ValidForceField,
    num_threads: int,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName,
    boat_distance_tolerance: float | None = None,
    boat_force_constant: float | None = None,
    boat_dihedral_tolerance: float = _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    boat_dihedral_force_constant: float = _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    boat_max_zero_dihedral_abs: float = _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    extra_dihedral_constraint_variants: Sequence[
        Sequence[GeometricConstraint] | _DihedralConstraintVariant
    ] = (),
    candidate_acceptor: Callable[[Chem.Mol], bool] | None = None,
    apply_dienophile_planarity_constraints: bool = False,
    allow_force_field_fallback: bool = True,
) -> Chem.Mol:
    symmetric_torsion_constraints = _reaction_coordinate_symmetric_seed_torsion_constraints(
        mol,
        topology,
    )
    dienophile_planarity_constraints = (
        _dienophile_substituent_planarity_constraints(
            mol,
            topology,
        )
        if apply_dienophile_planarity_constraints
        else ()
    )
    shape_constraints = (*symmetric_torsion_constraints, *dienophile_planarity_constraints)
    if shape_constraints:
        extra_dihedral_constraint_variants = _prepend_constraints_to_dihedral_variants(
            shape_constraints,
            extra_dihedral_constraint_variants,
        )
    if boat_distance_tolerance is not None and boat_force_constant is not None:
        optimized = _boat_cleanup_single_product_candidate(
            mol,
            topology,
            preferred_force_field=preferred_force_field,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            distance_tolerance=boat_distance_tolerance,
            force_constant=boat_force_constant,
            dihedral_tolerance=boat_dihedral_tolerance,
            dihedral_force_constant=boat_dihedral_force_constant,
            max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
            extra_dihedral_constraint_variants=extra_dihedral_constraint_variants,
            candidate_acceptor=candidate_acceptor,
            allow_force_field_fallback=allow_force_field_fallback,
        )
        if optimized.GetNumConformers() > 0:
            return optimized

    fixed_core_position_constraints = tuple(
        GeometricConstraint((atom_idx,)) for atom_idx in _product_embedding_frozen_atoms(topology)
    )
    fixed_core_constraints = (*fixed_core_position_constraints, *shape_constraints)
    fallback_order = (
        _force_field_fallback_order(preferred_force_field)
        if allow_force_field_fallback
        else (preferred_force_field,)
    )
    for fallback_force_field in fallback_order:
        optimized = _force_field_optimize_or_empty(
            mol,
            force_field=fallback_force_field,
            num_threads=num_threads,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            constraints=fixed_core_constraints,
        )
        valid = filter_conformers_by_valid_geometry(optimized)
        if valid.GetNumConformers() > 0:
            return valid
    return Chem.Mol()


def _boat_cleanup_single_product_candidate(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    preferred_force_field: ValidForceField,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName,
    distance_tolerance: float,
    force_constant: float,
    dihedral_tolerance: float,
    dihedral_force_constant: float,
    max_zero_dihedral_abs: float,
    extra_dihedral_constraint_variants: Sequence[
        Sequence[GeometricConstraint] | _DihedralConstraintVariant
    ],
    candidate_acceptor: Callable[[Chem.Mol], bool] | None,
    allow_force_field_fallback: bool = True,
) -> Chem.Mol:
    if mol.GetNumConformers() == 0:
        return _empty_conformer_mol(mol)

    constraint_variants = _merge_dihedral_constraint_variants(
        (),
        extra_dihedral_constraint_variants,
    )
    selected_variants = _select_dihedral_constraint_variants_for_product(
        mol,
        constraint_variants,
    )
    ring_position_variants = _boat_ring_target_variants()
    for constraint_variant in selected_variants:
        fallback_order = (
            _boat_cleanup_force_field_order(preferred_force_field)
            if allow_force_field_fallback
            else (preferred_force_field,)
        )
        for fallback_force_field in fallback_order:
            effective_max_steps = (
                max(max_steps, _DEFAULT_BOAT_RDKIT_FALLBACK_MAX_STEPS)
                if fallback_force_field in {"uff", "mmff94"}
                else max_steps
            )
            for ring_positions in ring_position_variants:
                optimized = _boat_restrained_optimize(
                    mol,
                    topology,
                    force_field=fallback_force_field,
                    max_steps=effective_max_steps,
                    fmax=fmax,
                    gfnff_optimizer=gfnff_optimizer,
                    distance_tolerance=distance_tolerance,
                    force_constant=force_constant,
                    dihedral_tolerance=dihedral_tolerance,
                    dihedral_force_constant=dihedral_force_constant,
                    max_zero_dihedral_abs=max_zero_dihedral_abs,
                    extra_dihedral_constraints=constraint_variant.constraints,
                    ring_positions=ring_positions,
                )
                viable = filter_conformers_by_boat_geometry(
                    filter_conformers_by_valid_geometry(optimized),
                    topology,
                    max_zero_dihedral_abs=max_zero_dihedral_abs,
                )
                if candidate_acceptor is not None:
                    viable = _filter_single_conformer_products_by_acceptor(
                        viable,
                        candidate_acceptor,
                    )
                if viable.GetNumConformers() > 0:
                    return viable

    return _empty_conformer_mol(mol)


def _boat_cleanup_force_field_order(
    preferred_force_field: ValidForceField,
) -> tuple[ValidForceField, ...]:
    if preferred_force_field == "gfnff":
        return ("gfnff", "mmff94", "uff")
    if preferred_force_field == "mmff94":
        return ("mmff94", "uff")
    return ("uff", "mmff94")


def _resolved_product_cleanup_force_field(
    product_cleanup_force_field: ValidForceField | None,
) -> ValidForceField:
    return product_cleanup_force_field or "gfnff"


def _product_cleanup_force_field_sequence(
    product_cleanup_force_field: ValidForceField | None,
) -> tuple[ValidForceField, ...]:
    if product_cleanup_force_field is not None:
        return (product_cleanup_force_field,)
    return ("gfnff", "mmff94")


def _set_product_cleanup_priority(mol: Chem.Mol, priority: int) -> None:
    for conf in mol.GetConformers():
        conf.SetIntProp(_PRODUCT_CLEANUP_PRIORITY_PROP, int(priority))


def _validated_or_repaired_product_candidates(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    preferred_force_field: ValidForceField,
    num_threads: int,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName,
) -> Chem.Mol:
    valid = filter_conformers_by_valid_geometry(mol)
    if valid.GetNumConformers() > 0:
        return valid
    return _restrained_cleanup_product_candidates(
        mol,
        topology,
        force_field=preferred_force_field,
        num_threads=num_threads,
        max_steps=max_steps,
        fmax=fmax,
        gfnff_optimizer=gfnff_optimizer,
    )


def filter_conformers_by_boat_geometry(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    min_ring_plane_rms: float = _DEFAULT_BOAT_MIN_RING_PLANE_RMS,
    min_dienophile_plane_distance: float = _DEFAULT_BOAT_MIN_DIENOPHILE_PLANE_DISTANCE,
    max_diene_plane_rms: float = _DEFAULT_BOAT_MAX_DIENE_PLANE_RMS,
    max_zero_dihedral_abs: float = _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    min_forming_normal_dot: float = _DEFAULT_BOAT_MIN_FORMING_NORMAL_DOT,
) -> Chem.Mol:
    filtered = Chem.Mol(mol)
    filtered.RemoveAllConformers()
    for conf in mol.GetConformers():
        if _is_boat_like_conformer(
            conf,
            topology,
            min_ring_plane_rms=min_ring_plane_rms,
            min_dienophile_plane_distance=min_dienophile_plane_distance,
            max_diene_plane_rms=max_diene_plane_rms,
            max_zero_dihedral_abs=max_zero_dihedral_abs,
            min_forming_normal_dot=min_forming_normal_dot,
        ):
            filtered.AddConformer(Chem.Conformer(conf), assignId=True)
    return filtered


def _bond_geometry_penalty(
    mol: Chem.Mol,
    conf: Chem.Conformer,
    *,
    max_length_ratio: float,
    min_length_ratio: float,
    min_angle_degrees: float,
    min_hydrogen_angle_degrees: float,
    max_angle_degrees: float,
    excluded_bond_pairs: set[tuple[int, int]] | None = None,
) -> float:
    positions = np.asarray(conf.GetPositions(), dtype=float)
    excluded_pairs = excluded_bond_pairs or set()
    penalty = 0.0
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if tuple(sorted((int(begin), int(end)))) in excluded_pairs:
            continue
        distance = float(np.linalg.norm(positions[begin] - positions[end]))
        if not np.isfinite(distance):
            return float("inf")
        min_distance = _min_reasonable_bond_length(bond) * min_length_ratio
        max_distance = _max_reasonable_bond_length(bond) * max_length_ratio
        if distance < min_distance:
            penalty += 100.0 * (min_distance - distance) ** 2
        elif distance > max_distance:
            penalty += 100.0 * (distance - max_distance) ** 2
    if min_angle_degrees > 0.0 or max_angle_degrees > 0.0:
        for atom in mol.GetAtoms():
            center = atom.GetIdx()
            neighbors = [neighbor.GetIdx() for neighbor in atom.GetNeighbors()]
            for first_idx, first in enumerate(neighbors):
                for second in neighbors[first_idx + 1 :]:
                    v1 = _unit_vector(positions[first] - positions[center])
                    v2 = _unit_vector(positions[second] - positions[center])
                    if not np.any(v1) or not np.any(v2):
                        return float("inf")
                    angle = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))
                    if not np.isfinite(angle):
                        return float("inf")
                    contains_hydrogen = (
                        mol.GetAtomWithIdx(first).GetAtomicNum() == 1
                        or mol.GetAtomWithIdx(second).GetAtomicNum() == 1
                    )
                    lower = (
                        max(min_angle_degrees, min_hydrogen_angle_degrees)
                        if contains_hydrogen
                        else min_angle_degrees
                    )
                    if angle < lower:
                        penalty += ((lower - angle) / 10.0) ** 2
                    if (
                        len(neighbors) >= 3
                        and max_angle_degrees > 0.0
                        and angle > max_angle_degrees
                    ):
                        penalty += ((angle - max_angle_degrees) / 10.0) ** 2
    return penalty


def _nonbonded_clash_penalty(
    mol: Chem.Mol,
    conf: Chem.Conformer,
    *,
    excluded_pairs: set[tuple[int, int]],
    min_vdw_ratio: float,
    min_distance: float,
) -> float:
    positions = np.asarray(conf.GetPositions(), dtype=float)
    penalty = 0.0
    for begin in range(mol.GetNumAtoms()):
        begin_radius = _atom_vdw_radius(mol.GetAtomWithIdx(begin))
        for end in range(begin + 1, mol.GetNumAtoms()):
            if (begin, end) in excluded_pairs:
                continue
            distance = float(np.linalg.norm(positions[begin] - positions[end]))
            if not np.isfinite(distance):
                return float("inf")
            end_radius = _atom_vdw_radius(mol.GetAtomWithIdx(end))
            vdw_ratio = distance / (begin_radius + end_radius)
            if distance < min_distance:
                penalty += 10.0 * (min_distance - distance) ** 2
            if vdw_ratio < min_vdw_ratio:
                penalty += 100.0 * (min_vdw_ratio - vdw_ratio) ** 2
    return penalty


def _is_boat_like_conformer(
    conf: Chem.Conformer,
    topology: FourPlusTwoTopology,
    *,
    min_ring_plane_rms: float,
    min_dienophile_plane_distance: float,
    max_diene_plane_rms: float,
    max_zero_dihedral_abs: float,
    min_forming_normal_dot: float,
) -> bool:
    if min_ring_plane_rms > 0.0 and _ring_plane_rms(conf, topology.ring_atoms) < min_ring_plane_rms:
        return False

    metrics = _boat_geometry_metrics(conf, topology)
    if max_diene_plane_rms > 0.0 and metrics["diene_plane_rms"] > max_diene_plane_rms:
        return False
    if max_zero_dihedral_abs > 0.0 and metrics["zero_dihedral_abs_max"] > max_zero_dihedral_abs:
        return False
    if (
        min_dienophile_plane_distance > 0.0
        and metrics["min_dienophile_plane_distance"] < min_dienophile_plane_distance
    ):
        return False
    if metrics["dienophile_same_side"] <= 0.0:
        return False
    return not (
        min_forming_normal_dot > 0.0 and metrics["forming_normal_dot"] < min_forming_normal_dot
    )


def _boat_geometry_metrics(
    conf: Chem.Conformer,
    topology: FourPlusTwoTopology,
) -> dict[str, float]:
    positions = np.asarray(conf.GetPositions(), dtype=float)
    diene_atoms = tuple(int(atom_idx) for atom_idx in topology.diene_atoms)
    dienophile_atoms = tuple(int(atom_idx) for atom_idx in topology.dienophile_atoms)
    diene_positions = positions[list(diene_atoms)]
    diene_center = diene_positions.mean(axis=0)
    diene_normal = _best_fit_plane_normal(diene_positions)
    diene_distances = (diene_positions - diene_center) @ diene_normal
    diene_plane_rms = float(np.sqrt(np.mean(diene_distances * diene_distances)))

    dienophile_distances = (positions[list(dienophile_atoms)] - diene_center) @ diene_normal
    if float(np.sum(dienophile_distances)) < 0.0:
        diene_normal = -diene_normal
        dienophile_distances = -dienophile_distances
    same_side = float(dienophile_distances[0] * dienophile_distances[1])
    min_distance = float(np.min(dienophile_distances))

    first_forming_vector = positions[dienophile_atoms[0]] - positions[diene_atoms[0]]
    second_forming_vector = positions[dienophile_atoms[1]] - positions[diene_atoms[-1]]
    forming_vector = first_forming_vector + second_forming_vector
    forming_norm = float(np.linalg.norm(forming_vector))
    forming_normal_dot = (
        abs(float(np.dot(forming_vector / forming_norm, diene_normal)))
        if forming_norm > 1.0e-8
        else 0.0
    )
    zero_dihedral_values = tuple(
        _dihedral_abs_from_zero_deg(_dihedral_deg(conf, atoms))
        for atoms in _boat_zero_dihedral_quads(topology)
    )
    return {
        "diene_plane_rms": diene_plane_rms,
        "dienophile_same_side": same_side,
        "min_dienophile_plane_distance": min_distance,
        "forming_normal_dot": forming_normal_dot,
        "zero_dihedral_abs_0": zero_dihedral_values[0],
        "zero_dihedral_abs_1": zero_dihedral_values[1],
        "zero_dihedral_abs_max": max(zero_dihedral_values),
    }


def _ring_plane_rms(conf: Chem.Conformer, ring_atoms: Sequence[int]) -> float:
    positions = np.asarray(conf.GetPositions(), dtype=float)[list(ring_atoms)]
    centered = positions - positions.mean(axis=0)
    if centered.shape[0] < 4:
        return 0.0
    normal = _best_fit_plane_normal(positions)
    distances = centered @ normal
    return float(np.sqrt(np.mean(distances * distances)))


def restrain_product_pool_to_boat_geometry(
    product_pool: Chem.Mol,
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
    extra_dihedral_constraint_variants: Sequence[
        Sequence[GeometricConstraint] | _DihedralConstraintVariant
    ] = (),
    precursor_reference: Chem.Mol | None = None,
    candidate_acceptor: Callable[[Chem.Mol], bool] | None = None,
    num_threads: int | None = None,
) -> Chem.Mol:
    if product_pool.GetNumConformers() == 0:
        return _empty_conformer_mol(product_pool)
    optimized = Chem.Mol(product_pool)
    optimized.RemoveAllConformers()
    ring_position_variants = _boat_ring_target_variants()
    constraint_variants = _merge_dihedral_constraint_variants(
        extra_dihedral_constraints,
        extra_dihedral_constraint_variants,
    )
    for product in get_mol_valid_confs(product_pool):
        for ring_positions in ring_position_variants:
            seed_pool = _boat_core_constrained_embed_seed_pool(
                product,
                topology,
                ring_positions,
                bounds_tolerance=max(
                    float(distance_tolerance),
                    _DEFAULT_BOAT_BOUNDS_TOLERANCE,
                ),
                precursor_reference=precursor_reference,
                num_threads=num_threads,
            )
            for seed in get_mol_valid_confs(seed_pool):
                seed_constraint_variants = _select_dihedral_constraint_variants_for_product(
                    seed,
                    constraint_variants,
                )
                for constraint_variant in seed_constraint_variants:
                    viable_seed = _boat_restrained_optimize_with_fallback(
                        seed,
                        topology,
                        max_steps=max_steps,
                        fmax=fmax,
                        gfnff_optimizer=gfnff_optimizer,
                        distance_tolerance=distance_tolerance,
                        force_constant=force_constant,
                        dihedral_tolerance=dihedral_tolerance,
                        dihedral_force_constant=dihedral_force_constant,
                        max_zero_dihedral_abs=max_zero_dihedral_abs,
                        extra_dihedral_constraints=constraint_variant.constraints,
                        ring_positions=ring_positions,
                        candidate_acceptor=candidate_acceptor,
                    )
                    for conf in viable_seed.GetConformers():
                        optimized.AddConformer(Chem.Conformer(conf), assignId=True)
    return optimized


def _merge_dihedral_constraint_variants(
    extra_dihedral_constraints: Sequence[GeometricConstraint],
    extra_dihedral_constraint_variants: Sequence[
        Sequence[GeometricConstraint] | _DihedralConstraintVariant
    ],
) -> tuple[_DihedralConstraintVariant, ...]:
    base = tuple(extra_dihedral_constraints)
    variants = tuple(
        variant
        if isinstance(variant, _DihedralConstraintVariant)
        else _DihedralConstraintVariant(tuple(variant))
        for variant in extra_dihedral_constraint_variants
    )
    if not variants:
        return (_DihedralConstraintVariant(base),)
    if not base:
        return variants
    return tuple(
        _DihedralConstraintVariant(
            (*base, *variant.constraints),
            precursor_reference_conf_id=variant.precursor_reference_conf_id,
        )
        for variant in variants
    )


def _prepend_constraints_to_dihedral_variants(
    constraints: Sequence[GeometricConstraint],
    variants: Sequence[Sequence[GeometricConstraint] | _DihedralConstraintVariant],
) -> tuple[_DihedralConstraintVariant, ...]:
    prefix = tuple(constraints)
    if not prefix:
        return tuple(
            variant
            if isinstance(variant, _DihedralConstraintVariant)
            else _DihedralConstraintVariant(tuple(variant))
            for variant in variants
        )
    if not variants:
        return (_DihedralConstraintVariant(prefix),)
    merged: list[_DihedralConstraintVariant] = []
    for variant in variants:
        normalized = (
            variant
            if isinstance(variant, _DihedralConstraintVariant)
            else _DihedralConstraintVariant(tuple(variant))
        )
        merged.append(
            _DihedralConstraintVariant(
                (*prefix, *normalized.constraints),
                precursor_reference_conf_id=normalized.precursor_reference_conf_id,
            )
        )
    return tuple(merged)


def _select_dihedral_constraint_variants_for_product(
    product: Chem.Mol,
    variants: Sequence[_DihedralConstraintVariant],
) -> tuple[_DihedralConstraintVariant, ...]:
    if product.GetNumConformers() != 1:
        return tuple(variants)
    conf = product.GetConformer(0)
    if conf.HasProp("PrecursorReferenceConfId"):
        reference_conf_id = conf.GetIntProp("PrecursorReferenceConfId")
        matched = tuple(
            variant
            for variant in variants
            if variant.precursor_reference_conf_id == reference_conf_id
        )
        if matched:
            static_fallbacks = tuple(
                variant for variant in variants if variant.precursor_reference_conf_id is None
            )
            return (*matched, *static_fallbacks)
    return tuple(variants)


def _boat_restrained_optimize_with_fallback(
    product: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName = "bfgs",
    distance_tolerance: float,
    force_constant: float,
    dihedral_tolerance: float = _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    dihedral_force_constant: float = _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    max_zero_dihedral_abs: float = _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    extra_dihedral_constraints: Sequence[GeometricConstraint] = (),
    ring_positions: np.ndarray,
    candidate_acceptor: Callable[[Chem.Mol], bool] | None = None,
) -> Chem.Mol:
    prevalidated = filter_conformers_by_boat_geometry(
        filter_conformers_by_valid_geometry(product),
        topology,
        max_zero_dihedral_abs=max_zero_dihedral_abs,
    )
    if candidate_acceptor is not None:
        prevalidated = _filter_single_conformer_products_by_acceptor(
            prevalidated,
            candidate_acceptor,
        )
    if prevalidated.GetNumConformers() > 0:
        return prevalidated

    for fallback_force_field in _boat_preopt_force_field_order():
        effective_max_steps = (
            max(max_steps, _DEFAULT_BOAT_RDKIT_FALLBACK_MAX_STEPS)
            if fallback_force_field in {"uff", "mmff94"}
            else max_steps
        )
        optimized = _boat_restrained_optimize(
            product,
            topology,
            force_field=fallback_force_field,
            max_steps=effective_max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            distance_tolerance=distance_tolerance,
            force_constant=force_constant,
            dihedral_tolerance=dihedral_tolerance,
            dihedral_force_constant=dihedral_force_constant,
            max_zero_dihedral_abs=max_zero_dihedral_abs,
            extra_dihedral_constraints=extra_dihedral_constraints,
            ring_positions=ring_positions,
        )
        viable = filter_conformers_by_boat_geometry(
            filter_conformers_by_valid_geometry(optimized),
            topology,
            max_zero_dihedral_abs=max_zero_dihedral_abs,
        )
        if candidate_acceptor is not None:
            viable = _filter_single_conformer_products_by_acceptor(viable, candidate_acceptor)
        if viable.GetNumConformers() > 0:
            return viable

    empty = Chem.Mol(product)
    empty.RemoveAllConformers()
    return empty


def _filter_single_conformer_products_by_acceptor(
    mol: Chem.Mol,
    acceptor: Callable[[Chem.Mol], bool],
) -> Chem.Mol:
    filtered = Chem.Mol(mol)
    filtered.RemoveAllConformers()
    for product in get_mol_valid_confs(mol):
        try:
            accepted = acceptor(product)
        except Exception:
            accepted = False
        if accepted:
            filtered.AddConformer(Chem.Conformer(product.GetConformer(0)), assignId=True)
    return filtered


def _boat_preopt_force_field_order() -> tuple[ValidForceField, ...]:
    return ("uff", "mmff94")


def fixed_core_product_sampling_with_constrained_embedding(
    product_seed: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    number_of_conformers: int,
    num_threads: int,
    substituent_torsion_samples: int = _DEFAULT_SUBSTITUENT_TORSION_SAMPLES,
    substituent_torsion_max_combinations: int = _DEFAULT_SUBSTITUENT_TORSION_MAX_COMBINATIONS,
    substituent_torsion_opt_max_steps: int = _DEFAULT_SUBSTITUENT_TORSION_OPT_MAX_STEPS,
    substituent_torsion_opt_fmax: float = _DEFAULT_SUBSTITUENT_TORSION_OPT_FMAX,
    apply_dienophile_planarity_constraints: bool = False,
) -> Chem.Mol:
    seed_pool = _ensure_conformer_pool(
        product_seed,
        target_confs=1,
        num_threads=num_threads,
    )
    seed_mols = tuple(get_mol_valid_confs(seed_pool))
    if not seed_mols:
        empty = Chem.Mol(seed_pool)
        empty.RemoveAllConformers()
        return empty
    frozen_atoms = _product_embedding_frozen_atoms(topology)
    torsion_seed_pool = _sample_ring_substituent_torsions(
        seed_pool,
        topology,
        torsion_samples=substituent_torsion_samples,
        max_combinations=substituent_torsion_max_combinations,
        num_threads=num_threads,
    )
    optimized_torsion_seed_pool = _optimize_substituent_torsion_seed_pool(
        torsion_seed_pool,
        topology,
        num_threads=num_threads,
        max_steps=substituent_torsion_opt_max_steps,
        fmax=substituent_torsion_opt_fmax,
        apply_dienophile_planarity_constraints=apply_dienophile_planarity_constraints,
    )
    if optimized_torsion_seed_pool.GetNumConformers() > 0:
        torsion_seed_pool = optimized_torsion_seed_pool
    if torsion_seed_pool.GetNumConformers() >= max(1, int(number_of_conformers)):
        return _merge_conformer_pools(seed_pool, torsion_seed_pool)
    embedded = constrained_embed(
        seed_pool,
        frozen_atoms,
        params=DEFAULT_PARAMS,
        number_of_conformers=number_of_conformers,
        num_threads=num_threads,
        enforce_chirality=False,
        ignore_smoothing_failures=True,
    )
    return _merge_conformer_pools(torsion_seed_pool, embedded)


def _prioritize_reaction_coordinate_internal_symmetric_conformers(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    max_error: float = _REACTION_COORDINATE_INTERNAL_SYMMETRY_MAX_ERROR,
) -> Chem.Mol:
    has_preferred = False
    symmetry_context = _reaction_coordinate_conformer_symmetry_context(mol, topology)
    for conf in mol.GetConformers():
        conformer_rms = _reaction_coordinate_conformer_symmetry_rms(
            mol,
            topology,
            conf,
            symmetry_context=symmetry_context,
        )
        if (
            conformer_rms is not None
            and conformer_rms <= _REACTION_COORDINATE_CONFORMER_SYMMETRY_MAX_RMS
        ):
            has_preferred = True
            break
        symmetry_error = _reaction_coordinate_internal_symmetry_error(
            mol,
            topology,
            conf,
        )
        if symmetry_error is not None and symmetry_error <= max_error:
            has_preferred = True
            break
    if not has_preferred:
        return mol
    return _sort_conformers_by_sampling_priority(mol, topology=topology)


def _force_field_optimize_or_empty(
    mol: Chem.Mol,
    *,
    force_field: ValidForceField,
    num_threads: int,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName = "bfgs",
    constraints: Any = None,
) -> Chem.Mol:
    try:
        return force_field_optimize(
            mol,
            force_field=force_field,
            numThreads=num_threads,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
            constraints=constraints,
        )
    except Exception:
        return Chem.Mol()


def _force_field_optimize_with_fallback(
    mol: Chem.Mol,
    *,
    preferred_force_field: ValidForceField,
    num_threads: int,
    max_steps: int,
    fmax: float,
    gfnff_optimizer: GFNFFOptimizerName = "bfgs",
) -> Chem.Mol:
    for fallback_force_field in _force_field_fallback_order(preferred_force_field):
        optimized = _force_field_optimize_or_empty(
            mol,
            force_field=fallback_force_field,
            num_threads=num_threads,
            max_steps=max_steps,
            fmax=fmax,
            gfnff_optimizer=gfnff_optimizer,
        )
        if optimized.GetNumConformers() > 0:
            return optimized
    empty = Chem.Mol(mol)
    empty.RemoveAllConformers()
    return empty


def _optimized_mol_force_field(mol: Chem.Mol, default: ValidForceField) -> ValidForceField:
    if mol.GetNumConformers() == 0:
        return default
    return _conformer_force_field(mol.GetConformer(0), default)


def _precursor_stereo_dihedral_window_constraints(
    context: ReactionPathContext,
    product_mol: Chem.Mol,
    *,
    topology: FourPlusTwoTopology | None = None,
    force_constant: float = _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
) -> tuple[GeometricConstraint, ...]:
    effective_topology = topology if topology is not None else detect_4plus2_topology(context)
    constraints: list[GeometricConstraint] = []
    seen: set[tuple[int, int, int, int]] = set()
    for _precursor_atoms, product_atoms, target in _strict_precursor_stereo_dihedral_targets(
        context.reactants_stereo_reference,
        product_mol,
        effective_topology,
    ):
        key = cast(tuple[int, int, int, int], tuple(int(atom_idx) for atom_idx in product_atoms))
        canonical_key = min(key, cast(tuple[int, int, int, int], tuple(reversed(key))))
        if canonical_key in seen:
            continue
        seen.add(canonical_key)
        if _dihedral_abs_from_zero_deg(target) <= 90.0:
            constraints.append(
                GeometricConstraint(
                    atoms=key,
                    lower=-89.0,
                    upper=89.0,
                    force_constant=force_constant,
                )
            )
        else:
            constraints.append(
                GeometricConstraint(
                    atoms=key,
                    target=180.0,
                    tolerance=89.0,
                    force_constant=force_constant,
                )
            )
    return tuple(constraints)


def stretch_4plus2_forming_bonds(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    target_distance_buffer: float | None = None,
    target_length_scale: float = _DEFAULT_4PLUS2_TS_BOND_LENGTH_SCALE,
    target_length_offset: float = _DEFAULT_4PLUS2_TS_BOND_LENGTH_OFFSET,
    target_bond_lengths_by_element_pair: Mapping[ElementPair, float] | None = None,
    force_field: ValidForceField,
    energy: float,
    converged: bool,
    role: str,
) -> Chem.Mol:
    stretched = Chem.Mol(product_mol)
    if stretched.GetNumConformers() == 0:
        raise ValueError("Product molecule must contain a conformer before bond stretching.")
    conf = Chem.Conformer(stretched.GetConformer(0))
    target_lengths = _stretched_forming_bond_target_lengths(
        product_mol,
        topology,
        target_distance_buffer=target_distance_buffer,
        target_length_scale=target_length_scale,
        target_length_offset=target_length_offset,
        target_bond_lengths_by_element_pair=target_bond_lengths_by_element_pair,
    )
    stretched_positions = _stretched_positions_by_fragment_translation(
        product_mol,
        topology,
        target_lengths,
    )
    if _is_reaction_coordinate_symmetric_seed(product_mol.GetConformer(0)):
        stretched_positions = _symmetrize_reaction_coordinate_internal_substituent_positions(
            product_mol,
            topology,
            stretched_positions,
        )
    stretched_positions = _planarize_dienophile_substituent_positions(
        product_mol,
        topology,
        stretched_positions,
    )
    conf.SetPositions(stretched_positions)
    stretched.RemoveAllConformers()
    _copy_conformer_metadata(product_mol.GetConformer(0), conf)
    _annotate_conformer(conf, force_field=force_field, energy=energy, converged=converged)
    conf.SetProp("TSGuessRole", role)
    stretched.AddConformer(conf, assignId=True)
    return stretched


def _force_field_fallback_order(
    preferred_force_field: ValidForceField,
) -> tuple[ValidForceField, ...]:
    fallback_order: tuple[ValidForceField, ...] = (
        ("gfnff", "mmff94", "uff") if preferred_force_field == "gfnff" else ("mmff94", "uff")
    )
    return (
        preferred_force_field,
        *tuple(ff for ff in fallback_order if ff != preferred_force_field),
    )


def _boat_ring_seed_variants(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[Chem.Mol, Chem.Mol]:
    ring_positions, mirrored_positions = _boat_ring_target_variants()
    return (
        _apply_boat_ring_seed_with_positions(mol, topology, ring_positions),
        _apply_boat_ring_seed_with_positions(mol, topology, mirrored_positions),
    )


def _target_stretched_bond_length(
    mol: Chem.Mol,
    begin: int,
    end: int,
    bond_type: Chem.BondType,
    buffer: float | None,
    target_bond_lengths_by_element_pair: Mapping[ElementPair, float] | None = None,
    target_length_scale: float = _DEFAULT_4PLUS2_TS_BOND_LENGTH_SCALE,
    target_length_offset: float = _DEFAULT_4PLUS2_TS_BOND_LENGTH_OFFSET,
) -> float:
    element_pair = _element_pair_key(mol, begin, end)
    if target_bond_lengths_by_element_pair is not None:
        target_length = target_bond_lengths_by_element_pair.get(element_pair)
        if target_length is not None:
            if target_length <= 0.0:
                raise ValueError("TS forming bond target lengths must be positive.")
            return target_length

    periodic_table = Chem.GetPeriodicTable()
    covalent = periodic_table.GetRcovalent(
        mol.GetAtomWithIdx(begin).GetAtomicNum()
    ) + periodic_table.GetRcovalent(mol.GetAtomWithIdx(end).GetAtomicNum())
    if buffer is None:
        product_bond_length = float(
            mol.GetConformer(0)
            .GetAtomPosition(begin)
            .Distance(mol.GetConformer(0).GetAtomPosition(end))
        )
        target = target_length_scale * product_bond_length + target_length_offset
        if target <= 0.0:
            raise ValueError("TS forming bond length transform must produce a positive target.")
        return target

    order_factor = {
        Chem.BondType.SINGLE: 1.00,
        Chem.BondType.AROMATIC: 0.92,
        Chem.BondType.DOUBLE: 0.88,
        Chem.BondType.TRIPLE: 0.78,
    }.get(bond_type, 1.00)
    return covalent * order_factor + buffer


def _stretched_forming_bond_target_lengths(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    *,
    target_distance_buffer: float | None = None,
    target_length_scale: float = _DEFAULT_4PLUS2_TS_BOND_LENGTH_SCALE,
    target_length_offset: float = _DEFAULT_4PLUS2_TS_BOND_LENGTH_OFFSET,
    target_bond_lengths_by_element_pair: Mapping[ElementPair, float] | None = None,
) -> dict[tuple[int, int], float]:
    element_pair_targets = (
        _normalize_element_pair_lengths(target_bond_lengths_by_element_pair)
        if target_bond_lengths_by_element_pair is not None
        else None
    )
    target_lengths: dict[tuple[int, int], float] = {}
    for begin, end in topology.forming_bonds:
        bond = product_mol.GetBondBetweenAtoms(begin, end)
        if bond is None:
            raise ValueError("4+2 forming bond is missing from product topology.")
        target_lengths[(int(begin), int(end))] = _target_stretched_bond_length(
            product_mol,
            int(begin),
            int(end),
            bond.GetBondType(),
            target_distance_buffer,
            element_pair_targets,
            target_length_scale,
            target_length_offset,
        )
    return target_lengths


def _element_pair_key(mol: Chem.Mol, begin: int, end: int) -> ElementPair:
    symbols = (
        mol.GetAtomWithIdx(begin).GetSymbol(),
        mol.GetAtomWithIdx(end).GetSymbol(),
    )
    return cast(ElementPair, tuple(sorted(symbols)))


def _normalize_element_pair_lengths(
    lengths: Mapping[ElementPair, float],
) -> dict[ElementPair, float]:
    normalized: dict[ElementPair, float] = {}
    for pair, length in lengths.items():
        if len(pair) != 2:
            raise ValueError("TS forming bond target keys must contain exactly two elements.")
        if length <= 0.0:
            raise ValueError("TS forming bond target lengths must be positive.")
        normalized[cast(ElementPair, tuple(sorted(pair)))] = float(length)
    return normalized


def _stretched_positions_by_fragment_translation(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    target_lengths: dict[tuple[int, int], float],
) -> np.ndarray:
    positions = np.asarray(product_mol.GetConformer(0).GetPositions(), dtype=float).copy()
    fragment_a, fragment_b = _fragments_after_removing_forming_bonds(product_mol, topology)
    translating_fragment = (
        set(topology.diene_atoms)
        if set(topology.diene_atoms) in (fragment_a, fragment_b)
        else fragment_a
    )
    stationary_fragment = fragment_b if translating_fragment == fragment_a else fragment_a

    return _translate_fragment_to_forming_bond_targets(
        positions,
        topology,
        moving_fragment=translating_fragment,
        stationary_fragment=stationary_fragment,
        target_lengths=target_lengths,
    )


def _translate_fragment_to_forming_bond_targets(
    positions: np.ndarray,
    topology: FourPlusTwoTopology,
    *,
    moving_fragment: set[int],
    stationary_fragment: set[int],
    target_lengths: Mapping[tuple[int, int], float],
    max_iterations: int = 8,
) -> np.ndarray:
    adjusted = np.asarray(positions, dtype=float).copy()
    moving_atoms = sorted(int(atom_idx) for atom_idx in moving_fragment)
    if not moving_atoms:
        return adjusted
    pairs: list[tuple[int, int, float]] = []
    for begin, end in topology.forming_bonds:
        if begin in moving_fragment and end in stationary_fragment:
            moving_atom, fixed_atom = int(begin), int(end)
        elif end in moving_fragment and begin in stationary_fragment:
            moving_atom, fixed_atom = int(end), int(begin)
        else:
            continue
        current = float(np.linalg.norm(adjusted[moving_atom] - adjusted[fixed_atom]))
        target = _target_length_for_bond(target_lengths, (int(begin), int(end)), current)
        pairs.append((moving_atom, fixed_atom, target))
    if not pairs:
        return adjusted

    for _ in range(max_iterations):
        rows: list[np.ndarray] = []
        rhs: list[float] = []
        for moving_atom, fixed_atom, target in pairs:
            vector = adjusted[moving_atom] - adjusted[fixed_atom]
            distance = float(np.linalg.norm(vector))
            if distance <= 1.0e-8:
                continue
            delta = float(target) - distance
            rows.append(vector / distance)
            rhs.append(delta)
        if not rows:
            break
        matrix = np.vstack(rows)
        values = np.asarray(rhs, dtype=float)
        try:
            shift = np.linalg.lstsq(matrix, values, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(shift)):
            break
        step_norm = float(np.linalg.norm(shift))
        if step_norm <= 1.0e-5:
            break
        if step_norm > 1.5:
            shift *= 1.5 / step_norm
        adjusted[moving_atoms] += shift
    return adjusted


def _fragments_after_removing_forming_bonds(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[set[int], set[int]]:
    editable = Chem.RWMol(product_mol)
    for begin, end in topology.forming_bonds:
        if editable.GetBondBetweenAtoms(begin, end) is not None:
            editable.RemoveBond(begin, end)
    fragments = [set(map(int, fragment)) for fragment in Chem.GetMolFrags(editable.GetMol())]
    ring_fragments = [fragment for fragment in fragments if set(topology.ring_atoms) & fragment]
    if len(ring_fragments) != 2:
        raise ValueError("Removing 4+2 forming bonds must split the reacting ring into two parts.")
    return ring_fragments[0], ring_fragments[1]
