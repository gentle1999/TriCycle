"""Site-local DA suprafacial constraints using tetrahedral permutation parity.

All indices address explicit-H graphs. No depiction, wedge placement, CIP label
comparison, embedding, or energy-based rejection participates in enumeration.
"""

from __future__ import annotations

from typing import Any


def _double_relation(mol: Any, a: int, b: int, x: int, y: int) -> bool | None:
    """Whether references x/y lie on the same side of the source a=b bond."""
    from rdkit import Chem

    bond = mol.GetBondBetweenAtoms(a, b)
    stereo = bond.GetStereo()
    same_types = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
    opposite_types = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
    if stereo in (*same_types, *opposite_types):
        refs = tuple(bond.GetStereoAtoms())
        if bond.GetBeginAtomIdx() != a:
            refs = refs[::-1]
        return (stereo in same_types) ^ (x != refs[0]) ^ (y != refs[1])
    # Only small-ring endocyclic alkenes have an implicit cis relationship.
    # Macrocycles must retain their explicit E/Z or remain unconstrained.
    for cycle in mol.GetRingInfo().AtomRings():
        if len(cycle) >= 8 or a not in cycle or b not in cycle:
            continue
        i, j = cycle.index(a), cycle.index(b)
        if (i - j) % len(cycle) not in (1, len(cycle) - 1):
            continue
        xref = next(k for k in (cycle[(i - 1) % len(cycle)], cycle[(i + 1) % len(cycle)]) if k != b)
        yref = next(k for k in (cycle[(j - 1) % len(cycle)], cycle[(j + 1) % len(cycle)]) if k != a)
        return True ^ (x != xref) ^ (y != yref)
    return None


def site_stereo_constraints(
    ene: Any, diene: Any, ep: tuple[int, ...], dp: tuple[int, ...]
) -> tuple[tuple[int, int, int, int, bool], ...]:
    """Express source E/Z as same/opposite product substituent faces."""
    constraints = []
    a, b = ep
    if ene.GetBondBetweenAtoms(a, b).GetBondTypeAsDouble() == 2:
        left = [n.GetIdx() for n in ene.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() != b]
        right = [n.GetIdx() for n in ene.GetAtomWithIdx(b).GetNeighbors() if n.GetIdx() != a]
        for x in left:
            for y in right:
                same = _double_relation(ene, a, b, x, y)
                if same is not None:
                    constraints.append((a, x, b, y, same))
    a, b, c, d = dp
    offset = ene.GetNumAtoms()
    left = [n.GetIdx() for n in diene.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() != b]
    right = [n.GetIdx() for n in diene.GetAtomWithIdx(d).GetNeighbors() if n.GetIdx() != c]
    for x in left:
        for y in right:
            first = _double_relation(diene, a, b, x, c)
            second = _double_relation(diene, c, d, b, y)
            if first is not None and second is not None:
                constraints.append(
                    (a + offset, x + offset, d + offset, y + offset, first == second)
                )
    return tuple(constraints)


def _face(mol: Any, ring: tuple[int, ...], center: int, external: int) -> int | None:
    """Signed tetrahedral parity in the consistently oriented product ring frame."""
    from rdkit import Chem

    atom = mol.GetAtomWithIdx(center)
    tag = atom.GetChiralTag()
    if tag not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
        return None  # Equivalent ligands or explicitly non-enumerated labile atom.
    i = ring.index(center)
    previous, following = ring[i - 1], ring[(i + 1) % len(ring)]
    actual = [n.GetIdx() for n in atom.GetNeighbors()]
    if len(actual) != 4 or external in (previous, following):
        return None
    fourth = [n for n in actual if n not in (previous, following, external)]
    if len(fourth) != 1:
        raise ValueError("Invalid tetrahedral ring frame")
    desired = [previous, following, external, fourth[0]]
    permutation = [actual.index(n) for n in desired]
    swaps = sum(permutation[i] > permutation[j] for i in range(4) for j in range(i + 1, 4))
    return (1 if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW else -1) * (-1 if swaps % 2 else 1)


def constraints_hold(
    mol: Any, ring: tuple[int, ...], constraints: tuple[tuple[int, int, int, int, bool], ...]
) -> bool:
    for a, x, b, y, same in constraints:
        first, second = _face(mol, ring, a, x), _face(mol, ring, b, y)
        if first is not None and second is not None and ((first == second) != same):
            return False
    return True
