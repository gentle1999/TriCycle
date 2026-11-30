"""Local distance-bound recovery for neutral bridged [2.2.1] cores.

This module changes embedding proposals only. The original molecular graph and
stereochemical target remain authoritative for all downstream acceptance checks.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from rdkit import Chem, DistanceGeometry
from rdkit.Chem.rdDistGeom import EmbedParameters, GetMoleculeBoundsMatrix

# Motif-specific proposal envelopes, not relaxed geometry acceptance criteria.
# N/O use a narrower angle envelope than S. Retain original upper distance bounds.
_MIN_BRIDGE_ANGLE_DEGREES = {7: 90.0, 8: 90.0, 16: 80.0}


def _heteroatom_bridges(mol: Chem.Mol) -> list[tuple[int, int, int]]:
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if len(r) == 5]
    result = []
    for bridge in mol.GetAtoms():
        number = bridge.GetAtomicNum()
        if (number not in _MIN_BRIDGE_ANGLE_DEGREES or bridge.GetFormalCharge() != 0
                or bridge.GetIsAromatic() or bridge.GetDegree() != (3 if number == 7 else 2)
                or any(b.GetBondType() != Chem.BondType.SINGLE for b in bridge.GetBonds())):
            continue
        for ends in itertools.combinations(sorted(n.GetIdx() for n in bridge.GetNeighbors()), 2):
            endpoints = [mol.GetAtomWithIdx(i) for i in ends]
            if any(a.GetFormalCharge() or a.GetIsAromatic()
                   or any(b.GetBondType() != Chem.BondType.SINGLE for b in a.GetBonds())
                   or not ((a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3)
                           or (a.GetAtomicNum() == 7 and a.GetDegree() == 3
                               and a.GetHybridization() in (Chem.HybridizationType.SP2,
                                                           Chem.HybridizationType.SP3)))
                   for a in endpoints):
                continue
            core = {bridge.GetIdx(), *ends}
            containing = [r for r in rings if core <= r]
            if any(a & b == core for a, b in itertools.combinations(containing, 2)):
                result.append((ends[0], bridge.GetIdx(), ends[1]))
    return result



def _carbon_bridges_with_pyramidal_nitrogen(mol: Chem.Mol) -> list[tuple[int, int, int]]:
    """Find saturated one-carbon bridges with a neutral SP2 single-bond N head.

    This is the same two-five-membered-ring [2.2.1] topology as heteroatom
    recovery. Only the bridgehead N geometry proxy changes; carbon bridge
    angles are not explicitly widened.
    """
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if len(r) == 5]
    result = set()
    for first, second in itertools.combinations(rings, 2):
        shared = first & second
        if len(shared) != 3:
            continue
        for center in shared:
            bridge = mol.GetAtomWithIdx(center)
            ends = sorted(shared - {center})
            if (bridge.GetAtomicNum() != 6 or bridge.GetFormalCharge()
                    or bridge.GetIsAromatic()
                    or bridge.GetHybridization() != Chem.HybridizationType.SP3
                    or any(b.GetBondType() != Chem.BondType.SINGLE for b in bridge.GetBonds())
                    or any(mol.GetBondBetweenAtoms(center, i) is None for i in ends)):
                continue
            atoms = [mol.GetAtomWithIdx(i) for i in ends]
            if any(a.GetFormalCharge() or a.GetIsAromatic()
                   or any(b.GetBondType() != Chem.BondType.SINGLE for b in a.GetBonds())
                   or not ((a.GetAtomicNum() == 6
                            and a.GetHybridization() == Chem.HybridizationType.SP3)
                           or (a.GetAtomicNum() == 7 and a.GetDegree() == 3
                               and a.GetHybridization() in (Chem.HybridizationType.SP2,
                                                           Chem.HybridizationType.SP3)))
                   for a in atoms):
                continue
            if any(a.GetAtomicNum() == 7 and a.GetHybridization() == Chem.HybridizationType.SP2
                   for a in atoms):
                result.add((ends[0], center, ends[1]))
    return sorted(result)


def build_bridge_bounds(
    mol: Chem.Mol, params: EmbedParameters,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Return a smoothed local recovery matrix and a replayable change ledger.

    Require a connected molecule with a neutral N/O/S bicyclo[2.2.1] bridge,
    or a saturated carbon bridge with a neutral SP2 single-bond N bridgehead. A
    neutral, nonaromatic three-single-bond nitrogen in the matched bridge may
    pyramidalize in the bounds-building copy only. Other atom types, bond
    lengths, graph attributes and assigned stereochemistry are never edited.
    """
    work = Chem.Mol(mol)
    Chem.SanitizeMol(work)
    if len(Chem.GetMolFrags(work)) != 1:
        return None  # RDKit ignores explicit bounds for disconnected molecules.
    heteroatom_bridges = _heteroatom_bridges(work)
    carbon_bridges = _carbon_bridges_with_pyramidal_nitrogen(work)
    bridges = sorted(set(heteroatom_bridges + carbon_bridges))
    if not bridges:
        return None
    original = np.asarray(GetMoleculeBoundsMatrix(work, params), dtype=float)
    proxy = Chem.Mol(work)
    nitrogen = []
    for index in sorted({i for bridge in bridges for i in bridge}):
        atom = proxy.GetAtomWithIdx(index)
        if (atom.GetAtomicNum() == 7 and atom.GetFormalCharge() == 0
                and not atom.GetIsAromatic() and atom.GetDegree() == 3
                and atom.GetHybridization() == Chem.HybridizationType.SP2
                and all(b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds())):
            atom.SetHybridization(Chem.HybridizationType.SP3)
            nitrogen.append(index)
    # Build unsmoothed bounds to avoid retaining bounds propagated from the old
    # geometry. Preserve unrelated direct constraints; smooth only after edits.
    matrix = np.asarray(GetMoleculeBoundsMatrix(proxy, params, False), dtype=float)
    for bond in work.GetBonds():
        i, j = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        matrix[j, i], matrix[i, j] = original[j, i], original[i, j]
    angles: list[float | None] = []
    for first, bridge, second in bridges:
        if work.GetAtomWithIdx(bridge).GetAtomicNum() == 6:
            angles.append(None)  # N proxy only; no carbon-bridge angle relaxation.
            continue
        angle = _MIN_BRIDGE_ANGLE_DEGREES[work.GetAtomWithIdx(bridge).GetAtomicNum()]
        angles.append(angle)
        lengths = [matrix[max(i, bridge), min(i, bridge)] for i in (first, second)]
        lower = math.sqrt(lengths[0] ** 2 + lengths[1] ** 2 - 2 * lengths[0] * lengths[1]
                          * math.cos(math.radians(angle)))
        matrix[second, first] = min(matrix[second, first], lower)
        matrix[first, second] = original[first, second]
    if not DistanceGeometry.DoTriangleSmoothing(matrix):
        raise ValueError("Heteroatom-bridge recovery bounds failed triangle smoothing")
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite heteroatom-bridge recovery bounds")
    changes = []
    for i, j in itertools.combinations(range(work.GetNumAtoms()), 2):
        old = [float(original[j, i]), float(original[i, j])]
        new = [float(matrix[j, i]), float(matrix[i, j])]
        if not np.allclose(old, new, rtol=0, atol=1e-8):
            if new[0] > new[1]:
                raise ValueError("Inconsistent heteroatom-bridge recovery bounds")
            changes.append({"atom_indices": [i, j],
                            "atom_maps": [work.GetAtomWithIdx(k).GetAtomMapNum() for k in (i, j)],
                            "original_angstrom": old, "revised_angstrom": new})
    if not changes:
        return None
    return matrix, {
        "motif": ("neutral_carbon_bridge_with_nitrogen_bridgehead_bicyclo_2_2_1"
                  if carbon_bridges else "neutral_heteroatom_bridged_bicyclo_2_2_1"),
        "bridge_atom_indices": [list(b) for b in bridges],
        "bridge_atom_maps": [[work.GetAtomWithIdx(i).GetAtomMapNum() for i in b] for b in bridges],
        "pyramidal_nitrogen_atom_indices": nitrogen,
        "pyramidal_nitrogen_atom_maps": [work.GetAtomWithIdx(i).GetAtomMapNum() for i in nitrogen],
        "bridge_elements": [work.GetAtomWithIdx(b).GetSymbol() for _, b, _ in bridges],
        "minimum_bridge_angle_degrees": angles,
        "triangle_smoothing": True,
        "changes": changes,
    }
