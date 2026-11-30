"""Precursor and product stereochemical constraints."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product as cartesian_product
from typing import cast

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from .contracts import ReactionPathContext
from .embedding import check_conformer_isomer_consistency
from .force_fields import GeometricConstraint
from .geometry import (
    FourPlusTwoTopology,
    _annotate_conformer,
    _conformer_energy,
    _conformer_force_field,
    detect_4plus2_topology,
)
from .settings import (
    _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
    _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
    _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
    ValidForceField,
    _PrecursorStereoTarget,
)


@dataclass(frozen=True)
class _DihedralConstraintVariant:
    constraints: tuple[GeometricConstraint, ...]
    precursor_reference_conf_id: int | None = None


def _product_matches_precursor_axial_equatorial_signature(
    product_mol: Chem.Mol,
    context: ReactionPathContext,
    topology: FourPlusTwoTopology,
    *,
    margin: float = _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
) -> bool:
    if product_mol.GetNumConformers() != 1:
        return False
    targets = _strict_precursor_stereo_dihedral_targets(
        context.reactants_stereo_reference,
        product_mol,
        topology,
    )
    if not targets:
        return True
    conf = product_mol.GetConformer(0)
    for _precursor_atoms, product_atoms, target in targets:
        if not _product_stereo_target_matches_axial_equatorial_labels(
            product_mol,
            topology,
            conf,
            product_atoms,
            target=target,
            margin=margin,
        ):
            return False
    return True


def _product_stereo_target_matches_axial_equatorial_labels(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    conf: Chem.Conformer,
    product_atoms: tuple[int, int, int, int],
    *,
    target: float,
    margin: float = _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
) -> bool:
    positions = np.asarray(conf.GetPositions(), dtype=float).copy()
    precursor_substituent_pairs = _precursor_stereo_external_substituent_pairs(
        product_mol,
        topology,
        product_atoms,
    )
    if not precursor_substituent_pairs:
        return _dihedral_matches_precursor_stereo_target(
            _dihedral_from_positions(tuple(positions[idx] for idx in product_atoms)),
            target,
        )
    observed_labels: list[str] = []
    for anchor_atom, substituent_atom in precursor_substituent_pairs:
        labels = _ring_substituent_axial_equatorial_labels(
            product_mol,
            topology,
            conf,
            anchor_atom=anchor_atom,
            substituent_atom=substituent_atom,
            margin=margin,
        )
        if not labels:
            return False
        if len(labels) != 1:
            return False
        observed_labels.append(labels[0])
    allowed_label_sets = _precursor_stereo_target_allowed_axial_equatorial_label_sets(
        product_mol,
        topology,
        product_atoms,
        target=target,
    )
    return tuple(observed_labels) in allowed_label_sets


def _precursor_stereo_external_substituent_pairs(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    product_atoms: tuple[int, int, int, int],
) -> tuple[tuple[int, int], ...]:
    ring_atoms = {int(atom_idx) for atom_idx in topology.ring_atoms}
    pairs: list[tuple[int, int]] = []
    for substituent_atom, anchor_atom in (
        (int(product_atoms[0]), int(product_atoms[1])),
        (int(product_atoms[3]), int(product_atoms[2])),
    ):
        if anchor_atom not in ring_atoms or substituent_atom in ring_atoms:
            continue
        if product_mol.GetBondBetweenAtoms(anchor_atom, substituent_atom) is None:
            continue
        pairs.append((anchor_atom, substituent_atom))
    return tuple(pairs)


def _precursor_stereo_target_allowed_axial_equatorial_label_sets(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    product_atoms: tuple[int, int, int, int],
    *,
    target: float,
) -> tuple[tuple[str, ...], ...]:
    precursor_substituent_pairs = _precursor_stereo_external_substituent_pairs(
        product_mol,
        topology,
        product_atoms,
    )
    if not precursor_substituent_pairs:
        return ()
    if len(precursor_substituent_pairs) == 1:
        label = "axial" if _dihedral_abs_from_zero_deg(target) <= 90.0 else "equatorial"
        return ((label,),)
    allowed: set[tuple[str, ...]] = set()
    for ring_positions in _boat_ring_target_variants():
        template_positions = _template_ring_positions_by_atom(
            product_mol,
            topology,
            ring_positions,
            ring_scale=1.0,
        )
        template_ring_positions = template_positions[list(topology.ring_atoms)]
        template_ring_center = template_ring_positions.mean(axis=0)
        template_ring_normal = _best_fit_plane_normal(template_ring_positions)
        pair_options: list[tuple[tuple[str, int, np.ndarray], ...]] = []
        for anchor_atom, substituent_atom in precursor_substituent_pairs:
            anchor_position = template_positions[int(anchor_atom)]
            anchor_vector = anchor_position - template_ring_center
            options = tuple(
                (
                    label,
                    int(substituent_atom),
                    anchor_position + direction,
                )
                for label, direction in _precursor_stereo_template_label_directions(
                    template_ring_normal,
                    anchor_vector,
                )
            )
            if not options:
                return ()
            pair_options.append(options)
        for option_set in cartesian_product(*pair_options):
            positions_by_atom = {
                int(atom_idx): np.asarray(template_positions[int(atom_idx)], dtype=float)
                for atom_idx in topology.ring_atoms
            }
            labels: list[str] = []
            for label, substituent_atom, position in option_set:
                labels.append(label)
                positions_by_atom[int(substituent_atom)] = np.asarray(position, dtype=float)
            if not all(int(atom_idx) in positions_by_atom for atom_idx in product_atoms):
                continue
            value = _dihedral_from_positions(
                cast(
                    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                    tuple(positions_by_atom[int(atom_idx)] for atom_idx in product_atoms),
                )
            )
            if _dihedral_matches_precursor_stereo_target(value, target):
                allowed.add(tuple(labels))
    return tuple(sorted(allowed))


def _precursor_stereo_template_label_directions(
    ring_normal: np.ndarray,
    anchor_vector: np.ndarray,
) -> tuple[tuple[str, np.ndarray], ...]:
    normal = _safe_unit_vector(np.asarray(ring_normal, dtype=float))
    if float(np.linalg.norm(normal)) <= 1.0e-8:
        return ()
    radial = np.asarray(anchor_vector, dtype=float) - normal * float(np.dot(anchor_vector, normal))
    radial = _safe_unit_vector(radial)
    if float(np.linalg.norm(radial)) <= 1.0e-8:
        radial = _perpendicular_unit_vector(normal)
    tangent = _safe_unit_vector(np.cross(normal, radial))
    labeled_directions: list[tuple[str, np.ndarray]] = []
    for label, direction in (
        ("axial", normal),
        ("axial", -normal),
        ("equatorial", radial),
        ("equatorial", -radial),
        ("equatorial", tangent),
        ("equatorial", -tangent),
    ):
        unit = _safe_unit_vector(np.asarray(direction, dtype=float))
        if float(np.linalg.norm(unit)) <= 1.0e-8:
            continue
        duplicates_existing = any(
            label == existing_label and abs(float(np.dot(unit, existing_direction))) > 1.0 - 1.0e-8
            for existing_label, existing_direction in labeled_directions
        )
        if not duplicates_existing:
            labeled_directions.append((label, unit))
    return tuple(labeled_directions)


def _dihedral_matches_precursor_stereo_target(value: float, target: float) -> bool:
    abs_from_zero = _dihedral_abs_from_zero_deg(value)
    target_abs_from_zero = _dihedral_abs_from_zero_deg(target)
    if target_abs_from_zero <= 90.0:
        return abs_from_zero <= 90.0
    return abs_from_zero >= 90.0


def _ring_substituent_axial_equatorial_labels(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    conf: Chem.Conformer,
    *,
    anchor_atom: int,
    substituent_atom: int,
    margin: float = _DEFAULT_PRECURSOR_AXIAL_EQUATORIAL_MARGIN,
) -> tuple[str, ...]:
    if mol.GetBondBetweenAtoms(int(anchor_atom), int(substituent_atom)) is None:
        return ()
    positions = np.asarray(conf.GetPositions(), dtype=float)
    bond_vector = positions[int(substituent_atom)] - positions[int(anchor_atom)]
    if float(np.linalg.norm(bond_vector)) <= 1.0e-8:
        return ()
    ring_atom_set = {int(atom_idx) for atom_idx in topology.ring_atoms}
    if int(anchor_atom) not in ring_atom_set or int(substituent_atom) in ring_atom_set:
        return ()
    ring_positions = positions[list(topology.ring_atoms)]
    ring_center = ring_positions.mean(axis=0)
    normal = _best_fit_plane_normal(ring_positions)
    substituent_distance = abs(
        float(np.dot(positions[int(substituent_atom)] - ring_center, normal))
    )
    external_neighbors = tuple(
        int(neighbor.GetIdx())
        for neighbor in mol.GetAtomWithIdx(int(anchor_atom)).GetNeighbors()
        if int(neighbor.GetIdx()) not in ring_atom_set
    )
    if int(substituent_atom) not in external_neighbors:
        return ()
    if len(external_neighbors) >= 2:
        axial_atom = max(
            external_neighbors,
            key=lambda atom_idx: (
                abs(float(np.dot(positions[int(atom_idx)] - ring_center, normal))),
                -int(atom_idx),
            ),
        )
        return ("axial",) if int(substituent_atom) == axial_atom else ("equatorial",)

    ring_distances = np.abs((ring_positions - ring_center) @ normal)
    plane_thickness = float(np.max(ring_distances)) + max(0.0, float(margin))
    if substituent_distance <= plane_thickness:
        return ("equatorial",)
    return ("axial",)


def _best_fit_plane_normal(positions: np.ndarray) -> np.ndarray:
    centered = positions - positions.mean(axis=0)
    if centered.shape[0] < 3:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    try:
        normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
    except np.linalg.LinAlgError:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    norm = float(np.linalg.norm(normal))
    if norm <= 1.0e-8:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return normal / norm



def _labile_core_nitrogens(mol: Chem.Mol, topology: FourPlusTwoTopology) -> tuple[int, ...]:
    """Unspecified neutral trivalent N in the reacting ring or bridging it.

    These atoms define temporary conformer branches, not new product identities.
    Explicitly specified N stereo remains authoritative and is never replaced.
    """
    ring = set(topology.ring_atoms)
    return tuple(sorted((a.GetIdx() for a in mol.GetAtoms()
                         if a.GetAtomicNum() == 7 and a.GetFormalCharge() == 0
                         and not a.GetIsAromatic() and a.GetDegree() == 3
                         and a.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
                         and all(b.GetBondType() == Chem.BondType.SINGLE for b in a.GetBonds())
                         and (a.GetIdx() in ring
                              or sum(n.GetIdx() in ring for n in a.GetNeighbors()) >= 2)),
                        key=lambda i: (mol.GetAtomWithIdx(i).GetAtomMapNum(), i)))


def _temporary_nitrogen_stereo_variants(
    mol: Chem.Mol, topology: FourPlusTwoTopology, budget: int,
) -> tuple[tuple[Chem.Mol, int], ...]:
    """Partition the existing conformer budget across temporary N orientations."""
    nitrogen = _labile_core_nitrogens(mol, topology)
    count = 2 ** len(nitrogen)
    tags = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    variants = []
    for number, assignment in enumerate(cartesian_product(tags, repeat=len(nitrogen))):
        allocated = budget // count + int(number < budget % count)
        if not allocated:
            break
        variant = Chem.Mol(mol)
        variant.RemoveAllConformers()
        for index, tag in zip(nitrogen, assignment, strict=True):
            atom = variant.GetAtomWithIdx(index)
            atom.SetChiralTag(tag)
            atom.SetHybridization(Chem.HybridizationType.SP3)
        variants.append((variant, allocated))
    return tuple(variants)


def _core_nitrogen_handedness_constraints(
    mol: Chem.Mol, topology: FourPlusTwoTopology, *, tolerance: float, force_constant: float,
) -> tuple[GeometricConstraint, ...]:
    """Keep a sampled N branch and specified core centers during boat cleanup.

    Targets come from each seed, so opposite N orientations remain separate
    conformers. The original molecule's stereochemical tags are not changed.
    """
    nitrogen = _labile_core_nitrogens(mol, topology)
    if not nitrogen or mol.GetNumConformers() == 0:
        return ()
    centers = set(nitrogen) | {
        i for i in topology.ring_atoms
        if mol.GetAtomWithIdx(i).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    }
    conf = mol.GetConformer(0)
    constraints = []
    for center in sorted(centers):
        neighbors = sorted(mol.GetAtomWithIdx(center).GetNeighbors(),
                           key=lambda a: (a.GetAtomMapNum(), a.GetIdx()))
        if len(neighbors) < 3:
            continue
        quad = (neighbors[0].GetIdx(), center, neighbors[1].GetIdx(), neighbors[2].GetIdx())
        target = float(rdMolTransforms.GetDihedralDeg(conf, *quad))
        if not np.isfinite(target):
            continue
        # A dihedral interval crossing a planar configuration would not preserve
        # handedness. Narrow only to the distance from the nearest such plane.
        plane_distance = min(abs(target), abs(180.0 - abs(target)))
        if plane_distance <= 1e-6:
            continue
        constraints.append(GeometricConstraint(
            atoms=quad, target=target, tolerance=min(tolerance, plane_distance * 0.5),
            force_constant=force_constant,
        ))
    return tuple(constraints)


def filter_conformers_by_target_isomer(mol: Chem.Mol, target_mol: Chem.Mol) -> Chem.Mol:
    filtered = Chem.Mol(mol)
    filtered.RemoveAllConformers()
    for conf in mol.GetConformers():
        if _conformer_matches_target_isomer(conf, target_mol):
            filtered.AddConformer(Chem.Conformer(conf), assignId=True)
    return filtered


def _conformer_matches_target_isomer(conf: Chem.Conformer, target_mol: Chem.Mol) -> bool:
    try:
        return bool(check_conformer_isomer_consistency(Chem.Conformer(conf), target_mol))
    except Exception:
        return False


def _precursor_stereo_dihedral_constraints(
    context: ReactionPathContext,
    product_mol: Chem.Mol,
    *,
    topology: FourPlusTwoTopology | None = None,
    tolerance: float = _DEFAULT_BOAT_DIHEDRAL_TOLERANCE,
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
        constraints.append(
            GeometricConstraint(
                atoms=key,
                target=target,
                tolerance=tolerance,
                force_constant=force_constant,
            )
        )
    return tuple(constraints)


def _precursor_stereo_dihedral_constraint_variants(
    context: ReactionPathContext,
    product_mol: Chem.Mol,
    *,
    topology: FourPlusTwoTopology | None = None,
    precursor_reference_pool: Chem.Mol | None = None,
    tolerance: float = 35.0,
    force_constant: float = _DEFAULT_BOAT_DIHEDRAL_FORCE_CONSTANT,
) -> tuple[_DihedralConstraintVariant, ...]:
    effective_topology = topology if topology is not None else detect_4plus2_topology(context)
    static_constraints = _precursor_stereo_dihedral_constraints(
        context,
        product_mol,
        topology=effective_topology,
        tolerance=tolerance,
        force_constant=force_constant,
    )
    if precursor_reference_pool is None or precursor_reference_pool.GetNumConformers() == 0:
        return (_DihedralConstraintVariant(static_constraints),) if static_constraints else ()

    targets = _strict_precursor_stereo_dihedral_targets(
        context.reactants_stereo_reference,
        product_mol,
        effective_topology,
    )
    if not targets:
        return ()

    variants: list[_DihedralConstraintVariant] = []
    if static_constraints:
        variants.append(_DihedralConstraintVariant(static_constraints))
    for ref_conf in precursor_reference_pool.GetConformers():
        constraints: list[GeometricConstraint] = []
        for precursor_atoms, product_atoms, _static_target in targets:
            try:
                target = _dihedral_deg(ref_conf, precursor_atoms)
            except Exception:
                continue
            constraints.append(
                GeometricConstraint(
                    atoms=product_atoms,
                    target=target,
                    tolerance=tolerance,
                    force_constant=force_constant,
                )
            )
        if constraints:
            variants.append(
                _DihedralConstraintVariant(
                    tuple(constraints),
                    precursor_reference_conf_id=int(ref_conf.GetId()),
                )
            )
    if not variants and static_constraints:
        return (_DihedralConstraintVariant(static_constraints),)
    return tuple(variants)


def _precursor_stereo_dihedral_targets(
    precursor_reference: Chem.Mol,
    product_mol: Chem.Mol,
) -> tuple[_PrecursorStereoTarget, ...]:
    product_by_map = {
        atom.GetAtomMapNum(): int(atom.GetIdx())
        for atom in product_mol.GetAtoms()
        if atom.GetAtomMapNum() != 0
    }
    targets: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int], float]] = []
    for bond in precursor_reference.GetBonds():
        stereo = bond.GetStereo()
        if stereo not in (Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS):
            if stereo == Chem.BondStereo.STEREOZ:
                target = 0.0
            elif stereo == Chem.BondStereo.STEREOE:
                target = 180.0
            else:
                continue
        else:
            target = 0.0 if stereo == Chem.BondStereo.STEREOCIS else 180.0
        stereo_atoms = tuple(int(atom_idx) for atom_idx in bond.GetStereoAtoms())
        if len(stereo_atoms) != 2:
            continue
        precursor_atoms = (
            stereo_atoms[0],
            int(bond.GetBeginAtomIdx()),
            int(bond.GetEndAtomIdx()),
            stereo_atoms[1],
        )
        mapped_atoms: list[int] = []
        for precursor_atom_idx in precursor_atoms:
            map_num = precursor_reference.GetAtomWithIdx(precursor_atom_idx).GetAtomMapNum()
            if map_num == 0 or map_num not in product_by_map:
                mapped_atoms = []
                break
            mapped_atoms.append(product_by_map[map_num])
        if len(mapped_atoms) == 4 and len(set(mapped_atoms)) == 4:
            targets.append(
                (
                    cast(tuple[int, int, int, int], tuple(precursor_atoms)),
                    cast(tuple[int, int, int, int], tuple(mapped_atoms)),
                    target,
                )
            )
    return tuple(targets)


def _strict_precursor_stereo_dihedral_targets(
    precursor_reference: Chem.Mol,
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
) -> tuple[_PrecursorStereoTarget, ...]:
    return tuple(
        target
        for target in _precursor_stereo_dihedral_targets(precursor_reference, product_mol)
        if not _precursor_stereo_target_has_exempt_terminal_nitrogen(
            product_mol,
            topology,
            target[1],
        )
    )


def _precursor_stereo_target_has_exempt_terminal_nitrogen(
    product_mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    product_atoms: tuple[int, int, int, int],
) -> bool:
    forming_atoms = {
        int(atom_idx) for forming_bond in topology.forming_bonds for atom_idx in forming_bond
    }
    return any(
        int(atom_idx) in forming_atoms
        and product_mol.GetAtomWithIdx(int(atom_idx)).GetAtomicNum() == 7
        for atom_idx in (product_atoms[1], product_atoms[2])
    )


def _is_restored_reactant_endpoint_consistent(
    restored_reactant_pre_pose: Chem.Mol,
    target_reactants: Chem.Mol,
    *,
    topology_reference: Chem.Mol | None = None,
) -> bool:
    if restored_reactant_pre_pose.GetNumConformers() != 1:
        return False
    topology_target = topology_reference or target_reactants
    if not np.array_equal(
        Chem.GetAdjacencyMatrix(restored_reactant_pre_pose, useBO=True),
        Chem.GetAdjacencyMatrix(topology_target, useBO=True),
    ):
        return False
    try:
        reordered = _copy_conformer_positions_by_atom_identity(
            restored_reactant_pre_pose,
            target_reactants,
            force_field=_conformer_force_field(restored_reactant_pre_pose.GetConformer(0), "uff"),
            energy=_conformer_energy(restored_reactant_pre_pose.GetConformer(0), default=0.0),
            converged=False,
        )
        return bool(
            check_conformer_isomer_consistency(
                Chem.Conformer(reordered.GetConformer(0)),
                target_reactants,
            )
        )
    except Exception:
        return False


def _copy_conformer_positions_by_atom_identity(
    source_mol: Chem.Mol,
    target_mol: Chem.Mol,
    *,
    force_field: ValidForceField,
    energy: float,
    converged: bool,
) -> Chem.Mol:
    if source_mol.GetNumConformers() == 0:
        raise ValueError("source molecule must contain a conformer.")
    atom_indices = _match_atom_indices_by_identity(source_mol, target_mol)
    copied = Chem.Mol(target_mol)
    copied.RemoveAllConformers()
    source_conf = source_mol.GetConformer(0)
    conf = Chem.Conformer(target_mol.GetNumAtoms())
    for target_idx, source_idx in enumerate(atom_indices):
        conf.SetAtomPosition(int(target_idx), source_conf.GetAtomPosition(int(source_idx)))
    _annotate_conformer(conf, force_field=force_field, energy=energy, converged=converged)
    copied.AddConformer(conf, assignId=True)
    return copied


def _match_atom_indices_by_identity(source_mol: Chem.Mol, target_mol: Chem.Mol) -> tuple[int, ...]:
    source_by_map = {
        atom.GetAtomMapNum(): int(atom.GetIdx())
        for atom in source_mol.GetAtoms()
        if atom.GetAtomMapNum() != 0
    }
    source_hydrogens_by_heavy_map: dict[int, list[int]] = {}
    for source_atom in source_mol.GetAtoms():
        if source_atom.GetAtomicNum() != 1:
            continue
        heavy_neighbor_maps = [
            neighbor.GetAtomMapNum()
            for neighbor in source_atom.GetNeighbors()
            if neighbor.GetAtomicNum() > 1 and neighbor.GetAtomMapNum() != 0
        ]
        if len(heavy_neighbor_maps) == 1:
            source_hydrogens_by_heavy_map.setdefault(heavy_neighbor_maps[0], []).append(
                int(source_atom.GetIdx())
            )

    used_hydrogens_by_heavy_map: dict[int, int] = {}
    matched: list[int] = []
    for target_atom in target_mol.GetAtoms():
        target_map = target_atom.GetAtomMapNum()
        if target_map != 0 and target_map in source_by_map:
            source_idx = source_by_map[target_map]
        elif target_atom.GetAtomicNum() == 1:
            heavy_neighbor_maps = [
                neighbor.GetAtomMapNum()
                for neighbor in target_atom.GetNeighbors()
                if neighbor.GetAtomicNum() > 1 and neighbor.GetAtomMapNum() != 0
            ]
            if len(heavy_neighbor_maps) != 1:
                raise ValueError("Cannot match target hydrogen without one mapped heavy neighbor.")
            heavy_map = heavy_neighbor_maps[0]
            candidates = source_hydrogens_by_heavy_map.get(heavy_map, [])
            next_candidate = used_hydrogens_by_heavy_map.get(heavy_map, 0)
            if next_candidate >= len(candidates):
                raise ValueError("Cannot match target hydrogen to source molecule.")
            source_idx = candidates[next_candidate]
            used_hydrogens_by_heavy_map[heavy_map] = next_candidate + 1
        else:
            raise ValueError("Cannot match target atom to source molecule.")

        if source_mol.GetAtomWithIdx(source_idx).GetSymbol() != target_atom.GetSymbol():
            raise ValueError("Matched atom symbols do not agree.")
        matched.append(int(source_idx))
    return tuple(matched)


def _template_ring_positions_by_atom(
    mol: Chem.Mol,
    topology: FourPlusTwoTopology,
    ring_positions: np.ndarray,
    *,
    ring_scale: float,
) -> np.ndarray:
    positions = np.zeros((mol.GetNumAtoms(), 3), dtype=float)
    for local_idx, atom_idx in enumerate(_reaction_ordered_ring_atoms(topology)):
        positions[int(atom_idx)] = ring_positions[local_idx] * ring_scale
    return positions


def _boat_ring_target_variants() -> tuple[np.ndarray, np.ndarray]:
    ring_positions = _reaction_oriented_boat_coordinates()
    mirrored_positions = ring_positions.copy()
    mirrored_positions[:, 1] *= -1.0
    return ring_positions, mirrored_positions


def _safe_unit_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-8:
        return np.zeros(3, dtype=float)
    return vector / norm


def _perpendicular_unit_vector(axis: np.ndarray) -> np.ndarray:
    axis = _safe_unit_vector(axis)
    trial = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(float(np.dot(axis, trial))) > 0.9:
        trial = np.array([0.0, 1.0, 0.0], dtype=float)
    return _safe_unit_vector(np.cross(axis, trial))


def _reaction_ordered_ring_atoms(
    topology: FourPlusTwoTopology,
) -> tuple[int, int, int, int, int, int]:
    return (
        topology.dienophile_atoms[0],
        topology.diene_atoms[0],
        topology.diene_atoms[1],
        topology.diene_atoms[2],
        topology.diene_atoms[3],
        topology.dienophile_atoms[1],
    )


def _reaction_oriented_boat_coordinates() -> np.ndarray:
    # Unit-bond reaction-oriented boat template. In reaction ring order, the
    # diene atoms are nearly coplanar and both dienophile atoms sit on the same
    # side of that plane.
    coords = np.array(
        [
            [-0.8660254, -0.5, 0.21650635],
            [0.0, -0.75, -0.21650635],
            [0.8660254, -0.5, 0.21650635],
            [0.8660254, 0.5, 0.21650635],
            [0.0, 0.75, -0.21650635],
            [-0.8660254, 0.5, 0.21650635],
        ],
        dtype=float,
    )
    coords -= coords.mean(axis=0)
    return coords


def _dihedral_from_positions(
    positions: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> float:
    p0, p1, p2, p3 = positions
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm <= 1.0e-12:
        return 0.0
    b1 = b1 / b1_norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def _dihedral_deg(conf: Chem.Conformer, atoms: tuple[int, int, int, int]) -> float:
    return float(rdMolTransforms.GetDihedralDeg(conf, *atoms))


def _dihedral_abs_from_zero_deg(value: float) -> float:
    normalized = (float(value) + 180.0) % 360.0 - 180.0
    return abs(normalized)
