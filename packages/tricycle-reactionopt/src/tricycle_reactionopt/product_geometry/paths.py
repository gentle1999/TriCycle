"""Product conformer construction and product-derived TS guesses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rdkit import Chem

from .contracts import (
    ProductConformer,
    ProductConformerSet,
    ProductTransitionStateGuess,
    ProductTransitionStateGuessSet,
    ReactionPathContext,
    builder_metadata,
)
from .force_fields import GFNFFOptimizerName
from .geometry import (
    FourPlusTwoTopology,
    _conformer_energy,
    _conformer_force_field,
    detect_4plus2_topology,
)
from .molecules import get_mol_valid_confs
from .sampling import (
    _normalize_element_pair_lengths,
    _positions_match_by_rms_and_directional_hydrogens,
    _single_conformer_has_valid_path_geometry,
    _validate_diversity_pruning_thresholds,
    build_4plus2_product_conformers,
    stretch_4plus2_forming_bonds,
)
from .settings import (
    _DEFAULT_4PLUS2_TS_BOND_LENGTH_OFFSET,
    _DEFAULT_4PLUS2_TS_BOND_LENGTH_SCALE,
    _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    _DEFAULT_BOAT_MAX_DIENE_PLANE_RMS,
    _DEFAULT_BOAT_MAX_ZERO_DIHEDRAL_ABS,
    _DEFAULT_BOAT_MIN_DIENOPHILE_PLANE_DISTANCE,
    _DEFAULT_BOAT_MIN_FORMING_NORMAL_DOT,
    _DEFAULT_BOAT_MIN_RING_PLANE_RMS,
    _DEFAULT_CLASH_RATIO_THRESHOLD,
    _DEFAULT_DIRECTIONAL_HYDROGEN_ANGLE_THRESHOLD,
    _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
    _DEFAULT_PRECURSOR_REFERENCE_MAX_RMS,
    _DEFAULT_PRODUCT_RMS_THRESHOLD,
    _DEFAULT_SUBSTITUENT_TORSION_MAX_COMBINATIONS,
    _DEFAULT_SUBSTITUENT_TORSION_OPT_FMAX,
    _DEFAULT_SUBSTITUENT_TORSION_OPT_MAX_STEPS,
    _DEFAULT_SUBSTITUENT_TORSION_SAMPLES,
    _REACTION_COORDINATE_SYMMETRY_GROUP_PROP,
    _REACTION_COORDINATE_SYMMETRY_ORDER_PROP,
    ElementPair,
    ValidForceField,
)
from .stereo import (
    _product_matches_precursor_axial_equatorial_signature,
)
from .symmetry import _is_reaction_coordinate_symmetric_seed
from .torsions import (
    _conformer_product_cleanup_priority,
)


def build_4plus2_product_conformer_set(
    context: ReactionPathContext,
    *,
    force_field: ValidForceField = "gfnff",
    product_cleanup_force_field: ValidForceField | None = None,
    product_target_confs: int = 10,
    num_threads: int = 4,
    max_steps: int = 200,
    fmax: float = 0.01,
    max_product_confs: int = 10,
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
    product_rms_threshold: float = _DEFAULT_PRODUCT_RMS_THRESHOLD,
    directional_hydrogen_angle_threshold: float = _DEFAULT_DIRECTIONAL_HYDROGEN_ANGLE_THRESHOLD,
) -> ProductConformerSet:
    topology = detect_4plus2_topology(context)
    product_pool = build_4plus2_product_conformers(
        context,
        topology,
        force_field=force_field,
        product_cleanup_force_field=product_cleanup_force_field,
        target_confs=product_target_confs,
        num_threads=num_threads,
        max_steps=max_steps,
        fmax=fmax,
        gfnff_optimizer=gfnff_optimizer,
        max_confs=max_product_confs,
        boat_distance_tolerance=boat_distance_tolerance,
        boat_force_constant=boat_force_constant,
        boat_dihedral_tolerance=boat_dihedral_tolerance,
        boat_dihedral_force_constant=boat_dihedral_force_constant,
        boat_min_ring_plane_rms=boat_min_ring_plane_rms,
        boat_min_dienophile_plane_distance=boat_min_dienophile_plane_distance,
        boat_max_diene_plane_rms=boat_max_diene_plane_rms,
        boat_max_zero_dihedral_abs=boat_max_zero_dihedral_abs,
        boat_min_forming_normal_dot=boat_min_forming_normal_dot,
        substituent_torsion_samples=substituent_torsion_samples,
        substituent_torsion_max_combinations=substituent_torsion_max_combinations,
        substituent_torsion_opt_max_steps=substituent_torsion_opt_max_steps,
        substituent_torsion_opt_fmax=substituent_torsion_opt_fmax,
        precursor_reference_max_rms=precursor_reference_max_rms,
        precursor_axial_equatorial_margin=precursor_axial_equatorial_margin,
        product_rms_threshold=product_rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
    )
    if product_pool.GetNumConformers() == 0:
        raise ValueError("No product conformer passed 4+2 fixed-core sampling filters.")

    product_guess_mols = tuple(get_mol_valid_confs(product_pool))
    guesses = tuple(
        ProductConformer(product=mol, metadata=builder_metadata(
            builder_name="4+2-product-conformers", builder_type="product",
            source_endpoint_index=index, precursor_stereochemistry_consistent=True,
        ))
        for index, mol in enumerate(product_guess_mols)
        if _product_matches_precursor_axial_equatorial_signature(
            mol, context, topology, margin=precursor_axial_equatorial_margin,
        )
    )
    if not guesses:
        raise ValueError("No product conformer preserved 4+2 precursor stereochemistry.")
    return ProductConformerSet(guesses=guesses, metadata=builder_metadata(
        builder_name="4+2-product-conformers", builder_type="product_set", topology=topology,
    ))


def build_4plus2_product_stretch_path_guesses(
    context: ReactionPathContext,
    product_set: ProductConformerSet,
    *,
    force_field: ValidForceField = "gfnff",
    ts_bond_distance_buffer: float | None = None,
    ts_bond_length_scale: float = _DEFAULT_4PLUS2_TS_BOND_LENGTH_SCALE,
    ts_bond_length_offset: float = _DEFAULT_4PLUS2_TS_BOND_LENGTH_OFFSET,
    ts_bond_target_lengths: Mapping[ElementPair, float] | None = None,
    ts_rms_threshold: float = _DEFAULT_PRODUCT_RMS_THRESHOLD,
    directional_hydrogen_angle_threshold: float = _DEFAULT_DIRECTIONAL_HYDROGEN_ANGLE_THRESHOLD,
    precursor_axial_equatorial_margin: float = _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
) -> ProductTransitionStateGuessSet:
    topology = detect_4plus2_topology(context)
    if ts_bond_target_lengths is not None:
        ts_element_targets = _normalize_element_pair_lengths(ts_bond_target_lengths)
    else:
        ts_element_targets = None

    guesses: list[ProductTransitionStateGuess] = []
    rejected_precursor_stereo_product_paths = 0
    ts_precursor_stereo_label_mismatch_paths = 0
    for product_idx, product_entry in enumerate(product_set.guesses):
        product_mol = product_entry.product
        product_metadata = product_entry.metadata or {}
        source_endpoint_index = int(product_metadata.get("source_endpoint_index", product_idx))
        if product_metadata.get("precursor_stereochemistry_consistent") is False:
            continue
        if not _product_matches_precursor_axial_equatorial_signature(
            product_mol,
            context,
            topology,
            margin=precursor_axial_equatorial_margin,
        ):
            rejected_precursor_stereo_product_paths += 1
            continue
        ts_mol = stretch_4plus2_forming_bonds(
            product_mol,
            topology,
            target_distance_buffer=ts_bond_distance_buffer,
            target_length_scale=ts_bond_length_scale,
            target_length_offset=ts_bond_length_offset,
            target_bond_lengths_by_element_pair=ts_element_targets,
            force_field=_conformer_force_field(product_mol.GetConformer(0), force_field),
            energy=_conformer_energy(product_mol.GetConformer(0), default=0.0),
            converged=False,
            role="transition-state",
        )
        ts_precursor_stereochemistry_consistent = (
            _product_matches_precursor_axial_equatorial_signature(
                ts_mol,
                context,
                topology,
                margin=precursor_axial_equatorial_margin,
            )
        )
        if not ts_precursor_stereochemistry_consistent:
            ts_precursor_stereo_label_mismatch_paths += 1
        guess_metadata = builder_metadata(
            builder_name="4+2-product-stretch",
            builder_type="single_ended_path",
            source_endpoint_index=source_endpoint_index,
            precursor_stereochemistry_consistent=product_metadata.get(
                "precursor_stereochemistry_consistent"
            ),
            transition_state_precursor_stereochemistry_consistent=(
                ts_precursor_stereochemistry_consistent
            ),
            product_metadata=product_entry.metadata,
            forming_bonds=topology.forming_bonds,
            diene_atoms=topology.diene_atoms,
            dienophile_atoms=topology.dienophile_atoms,
        )
        guess = ProductTransitionStateGuess(
            transition_state=ts_mol,
            product=product_mol,
            metadata=guess_metadata,
        )
        guesses.append(guess)
    geometry_filtered_guesses: list[ProductTransitionStateGuess] = []
    rejected_path_geometry_paths = 0
    for guess in guesses:
        if _has_valid_4plus2_path_guess_geometry(guess, topology):
            geometry_filtered_guesses.append(guess)
        else:
            rejected_path_geometry_paths += 1
    pruned_guesses = _prune_path_guesses_by_transition_state_rms(
        geometry_filtered_guesses,
        rms_threshold=ts_rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
    )
    return ProductTransitionStateGuessSet(
        guesses=pruned_guesses,
        metadata=builder_metadata(
            builder_name="4+2-product-stretch",
            builder_type="single_ended_path_set",
            topology=topology,
            ts_rms_threshold=ts_rms_threshold,
            ts_rms_atom_scope="heavy_atoms_with_directional_hydrogen_guard",
            directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
            num_input_paths=len(guesses),
            num_rejected_precursor_stereo_product_paths=(rejected_precursor_stereo_product_paths),
            num_rejected_precursor_stereo_ts_paths=0,
            num_ts_precursor_stereo_label_mismatch_paths=(ts_precursor_stereo_label_mismatch_paths),
            num_rejected_path_geometry_paths=rejected_path_geometry_paths,
            num_pruned_duplicate_ts_paths=len(geometry_filtered_guesses) - len(pruned_guesses),
        ),
    )

def _has_valid_4plus2_path_guess_geometry(
    guess: ProductTransitionStateGuess,
    topology: FourPlusTwoTopology,
) -> bool:
    if guess.product is not None and not _single_conformer_has_valid_path_geometry(
        guess.product,
        excluded_bond_pairs=(),
        check_nonbonded_clash=True,
        min_clash_vdw_ratio=_DEFAULT_CLASH_RATIO_THRESHOLD,
    ):
        return False
    return not (
        guess.transition_state is not None
        and not _single_conformer_has_valid_path_geometry(
            guess.transition_state,
            excluded_bond_pairs=topology.forming_bonds,
            check_nonbonded_clash=True,
            min_clash_vdw_ratio=0.50,
        )
    )

def _prune_path_guesses_by_transition_state_rms(
    guesses: Sequence[ProductTransitionStateGuess],
    *,
    rms_threshold: float,
    directional_hydrogen_angle_threshold: float,
) -> tuple[ProductTransitionStateGuess, ...]:
    _validate_diversity_pruning_thresholds(
        rms_threshold=rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
    )
    if rms_threshold <= 0.0 or len(guesses) <= 1:
        return tuple(guesses)

    kept: list[ProductTransitionStateGuess] = []
    for guess in guesses:
        if guess.transition_state is None:
            kept.append(guess)
            continue
        if all(
            not _single_conformer_mols_match_by_rms_and_directional_hydrogens(
                guess.transition_state,
                kept_guess.transition_state,
                rms_threshold=rms_threshold,
                directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
            )
            or _path_guess_product_diversity_key(guess)
            != _path_guess_product_diversity_key(kept_guess)
            for kept_guess in kept
            if kept_guess.transition_state is not None
        ):
            kept.append(guess)
    return tuple(kept)

def _path_guess_product_diversity_key(guess: ProductTransitionStateGuess) -> tuple[Any, ...]:
    if guess.product is None or guess.product.GetNumConformers() == 0:
        return (None,)
    conf = guess.product.GetConformer(0)
    return (
        _conformer_product_cleanup_priority(conf),
        _is_reaction_coordinate_symmetric_seed(conf),
        conf.GetIntProp(_REACTION_COORDINATE_SYMMETRY_GROUP_PROP)
        if conf.HasProp(_REACTION_COORDINATE_SYMMETRY_GROUP_PROP)
        else None,
        conf.GetIntProp(_REACTION_COORDINATE_SYMMETRY_ORDER_PROP)
        if conf.HasProp(_REACTION_COORDINATE_SYMMETRY_ORDER_PROP)
        else None,
        conf.GetProp("TSGuessRole") if conf.HasProp("TSGuessRole") else None,
    )

def _single_conformer_mols_match_by_rms_and_directional_hydrogens(
    probe: Chem.Mol,
    reference: Chem.Mol,
    *,
    rms_threshold: float,
    directional_hydrogen_angle_threshold: float,
) -> bool:
    if probe.GetNumAtoms() != reference.GetNumAtoms():
        raise ValueError("Cannot compare RMS between molecules with different atom counts.")
    if probe.GetNumConformers() != 1 or reference.GetNumConformers() != 1:
        raise ValueError("Path RMS pruning requires single-conformer molecules.")
    return _positions_match_by_rms_and_directional_hydrogens(
        probe,
        probe.GetConformer(0).GetPositions(),
        reference.GetConformer(0).GetPositions(),
        rms_threshold=rms_threshold,
        directional_hydrogen_angle_threshold=directional_hydrogen_angle_threshold,
    )
