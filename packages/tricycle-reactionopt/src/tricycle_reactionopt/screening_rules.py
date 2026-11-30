"""Graph predicates for the project-defined Diels–Alder substrate space."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from tricycle_core.errors import InvalidRequestError

ENE_SMARTS = "[#6+0,#7+0]=[#6+0,#7+0]"
ALKYNE_SMARTS = "[#6+0]#[#6+0]"
DIENE_SMARTS = "[#6+0,#7+0]=[#6+0,#7+0]-[#6+0,#7+0]=[#6+0,#7+0]"
BENZENE_SMARTS = "[c]1~[c]~[c]~[c]~[c]~[c]~1"


@dataclass(frozen=True)
class ScreeningRules:
    """Versioned acceptance policy; no atom-count or symmetry limits."""

    version: str = "da-substrates-v16"
    allowed_elements: tuple[str, ...] = ("C", "H", "O", "N", "F", "Cl", "S", "P")
    max_alkyl_radius: int = 2
    max_ene_sites: int = 1
    max_diene_sites: int = 1
    max_total_sites: int = 1
    max_multi_ring_atoms: int = 2
    max_rotatable_bonds: int = 6
    max_bridgehead_atoms: int = 0
    exclude_ring_ee_dienes: bool = True

    def __post_init__(self) -> None:
        if self.version != "da-substrates-v16":
            raise InvalidRequestError("unsupported screening rules version")
        if (
            not isinstance(self.allowed_elements, (tuple, list))
            or not self.allowed_elements
            or any(not isinstance(item, str) for item in self.allowed_elements)
            or len(set(self.allowed_elements)) != len(self.allowed_elements)
            or set(self.allowed_elements) - {"C", "H", "O", "N", "F", "Cl", "S", "P"}
        ):
            raise InvalidRequestError(
                "allowed_elements must be a unique subset of C H O N F Cl S P"
            )
        object.__setattr__(self, "allowed_elements", tuple(self.allowed_elements))
        if type(self.max_alkyl_radius) is not int or self.max_alkyl_radius < 0:
            raise InvalidRequestError("max_alkyl_radius must be a nonnegative integer")
        for name in ("max_ene_sites", "max_diene_sites", "max_total_sites"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise InvalidRequestError(f"{name} must be a positive integer")
        if type(self.max_multi_ring_atoms) is not int or self.max_multi_ring_atoms < 0:
            raise InvalidRequestError("max_multi_ring_atoms must be a nonnegative integer")
        if type(self.max_rotatable_bonds) is not int or self.max_rotatable_bonds < 0:
            raise InvalidRequestError("max_rotatable_bonds must be a nonnegative integer")
        if type(self.max_bridgehead_atoms) is not int or self.max_bridgehead_atoms < 0:
            raise InvalidRequestError("max_bridgehead_atoms must be a nonnegative integer")
        if type(self.exclude_ring_ee_dienes) is not bool:
            raise InvalidRequestError("exclude_ring_ee_dienes must be boolean")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ScreeningRules:
        unknown = set(value) - {"version", "allowed_elements", "max_alkyl_radius",
                                "max_ene_sites", "max_diene_sites", "max_total_sites",
                                "max_multi_ring_atoms", "max_rotatable_bonds",
                                "max_bridgehead_atoms", "exclude_ring_ee_dienes"}
        if unknown:
            raise InvalidRequestError(f"unknown screening rules: {sorted(unknown)}")
        return cls(**dict(value))

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["allowed_elements"] = list(self.allowed_elements)
        return result


@dataclass(frozen=True)
class ScreeningDecision:
    canonical_smiles: str
    ene_reason: str
    diene_reason: str
    alkyl_branches: tuple[tuple[int, ...], ...] = ()
    ene_site_count: int = 0
    diene_site_count: int = 0


@dataclass(frozen=True)
class ScreeningSites:
    """All accepted paths and their full-molecule symmetry equivalence classes."""

    ene: tuple[tuple[int, ...], ...]
    diene: tuple[tuple[int, ...], ...]
    blocked_diene_reasons: tuple[str, ...] = ()
    ene_classes: tuple[tuple[tuple[int, ...], ...], ...] = ()
    diene_classes: tuple[tuple[tuple[int, ...], ...], ...] = ()

    @property
    def ene_site_count(self) -> int:
        return len(self.ene_classes)

    @property
    def diene_site_count(self) -> int:
        return len(self.diene_classes)


def multi_ring_atom_count(molecule: Any) -> int:
    """Count atoms in at least three sanitized RDKit perceived rings ([R{3-}]).

    Counts cover the whole molecule, including aromatic atoms and disconnected
    fragments. This is neither a total-ring count nor a chemical cage classifier.
    The caller supplies a sanitized molecule with initialized SymmSSSR rings.
    """
    rings = molecule.GetRingInfo()
    return sum(rings.NumAtomRings(index) >= 3 for index in range(molecule.GetNumAtoms()))


def rotatable_bond_count(molecule: Any) -> int:
    """Count whole-molecule RDKit NonStrict rotatable bonds, including all fragments.

    Callers supply sanitized source graphs before explicit hydrogen addition.
    Bind NonStrict explicitly instead of relying on the descriptor's default mode.
    """
    from rdkit.Chem import rdMolDescriptors

    return rdMolDescriptors.CalcNumRotatableBonds(
        molecule, rdMolDescriptors.NumRotatableBondsOptions.NonStrict
    )


def bridgehead_atom_count(molecule: Any) -> int:
    """Count RDKit bridgehead atoms over the entire sanitized source graph.

    This is not an atom ring-membership count or an epoxide exclusion.
    Ordinary fused and spiro ring junctions alone do not establish bridgeheads.
    """
    from rdkit.Chem import rdMolDescriptors

    return rdMolDescriptors.CalcNumBridgeheadAtoms(molecule)


def has_ring_ee_diene(molecule: Any) -> bool:
    """Find a conjugated E,E diene whose three bonds share one perceived ring.

    Use the existing neutral C/N diene pattern and explicit RDKit E assignments.
    This whole-molecule stock gate is not a proof of s-cis inaccessibility.
    Acyclic E,E, E,Z, Z,Z and nonconjugated cyclic double bonds do not match.
    """
    from rdkit import Chem

    matching = Chem.Mol(molecule)
    Chem.Kekulize(matching)
    rings = tuple(frozenset(ring) for ring in matching.GetRingInfo().BondRings())
    query = Chem.MolFromSmarts(DIENE_SMARTS)
    for path in matching.GetSubstructMatches(query, maxMatches=0):
        left, central, right = (
            matching.GetBondBetweenAtoms(a, b)
            for a, b in zip(path[:-1], path[1:], strict=True)
        )
        if left.GetStereo() != Chem.BondStereo.STEREOE or (
            right.GetStereo() != Chem.BondStereo.STEREOE
        ):
            continue
        bonds = {left.GetIdx(), central.GetIdx(), right.GetIdx()}
        if any(bonds <= ring for ring in rings):
            return True
    return False


def site_equivalence_classes(
    molecule: Any, paths: tuple[tuple[int, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Partition paths modulo stereochemistry-preserving graph symmetry and reversal.

    Canonical SMILES of individually position-colored graphs provide exact path
    identities without enumerating a potentially factorial automorphism group.
    Aromatic bond types are retained, so an arbitrary Kekule assignment cannot
    break molecular symmetry. Original atom maps are annotations, not colors.
    Atom symmetry ranks only prepartition candidates; equal ranks alone never
    establish equivalence of correlated multi-atom paths.
    """
    from rdkit import Chem

    if len(paths) < 2:
        return tuple((path,) for path in paths)
    parent = Chem.Mol(molecule)
    for atom in parent.GetAtoms():
        atom.SetAtomMapNum(0)
    ranks = Chem.CanonicalRankAtoms(parent, breakTies=False, includeChirality=True,
                                    includeIsotopes=True, includeAtomMaps=False)
    buckets: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    for path in paths:
        ranked = tuple(ranks[index] for index in path)
        buckets.setdefault(min(ranked, ranked[::-1]), []).append(path)
    classes = []
    for bucket in buckets.values():
        if len(bucket) == 1:
            classes.append(tuple(bucket))
            continue
        identities: dict[str, list[tuple[int, ...]]] = {}
        for path in bucket:
            keys = []
            for direction in (path, path[::-1]):
                marked = Chem.Mol(parent)
                for position, index in enumerate(direction, 1):
                    marked.GetAtomWithIdx(index).SetAtomMapNum(position)
                keys.append(Chem.MolToSmiles(marked, isomericSmiles=True))
            identities.setdefault(min(keys), []).append(path)
        classes.extend(tuple(sorted(group)) for group in identities.values())
    return tuple(sorted(classes))


def benzene_ring_atoms(molecule: Any, query: Any = None) -> tuple[frozenset[int], ...]:
    """Find aromatic six-carbon cycles before or after Kekulization."""
    if query is None:
        from rdkit import Chem

        query = Chem.MolFromSmarts(BENZENE_SMARTS)
    return tuple(frozenset(ring) for ring in molecule.GetSubstructMatches(query, maxMatches=0)
                 if all(molecule.GetBondBetweenAtoms(a, b).GetIsAromatic()
                        for a, b in zip(ring, (*ring[1:], ring[0]), strict=True)))


def diene_site_reason(molecule: Any, path: tuple[int, ...], *,
                      benzene_rings: tuple[frozenset[int], ...] | None = None) -> str:
    """Classify one matched C/N double-single-double path in either direction.

    The topology gate inspects each perceived ring containing the central
    single bond. Exactly one flanking double bond in that same ring blocks
    the path, even when the other double bond belongs to a different ring.
    It does not inspect unrelated rings or prove s-cis accessibility. Callers
    supply a four-atom match of DIENE_SMARTS on a Kekule molecular graph.
    """
    if benzene_rings is None:
        benzene_rings = benzene_ring_atoms(molecule)
    # Neither reacting double bond may borrow a benzene-ring bond, even if
    # the complete four-atom path extends outside that ring (e.g. styrene).
    if any(set(path[:2]) <= ring or set(path[2:]) <= ring for ring in benzene_rings):
        return "benzene_ring_site"
    left, central, right = (
        molecule.GetBondBetweenAtoms(a, b) for a, b in zip(path[:-1], path[1:], strict=True)
    )
    if any(central.GetIdx() in ring
           and ((left.GetIdx() in ring) != (right.GetIdx() in ring))
           for ring in molecule.GetRingInfo().BondRings()):
        return "constrained_endocyclic_exocyclic_diene"
    return "accepted"


def _alkyl_decoration(atom: Any) -> bool:
    """Hydrogen or terminal neutral fluorine decorating a carbon skeleton."""
    return atom.GetAtomicNum() == 1 or (
        atom.GetAtomicNum() == 9
        and atom.GetFormalCharge() == 0
        and atom.GetNumRadicalElectrons() == 0
        and atom.GetDegree() == 1
    )


def terminal_alkyl_branches(molecule: Any) -> tuple[tuple[int, ...], ...]:
    """Find maximal saturated, acyclic C/H/F branches with one external bond.

    Two-ended linkers and components attached to a functional group at both
    ends have multiple boundary bonds and are not terminal alkyl substituents.
    Only carbon indices are returned on the original parsed graph. H and F
    decorate the carbon tree and do not supply attachments or radius layers.
    """
    from rdkit import Chem

    eligible = {
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if atom.GetAtomicNum() == 6
        and not atom.IsInRing()
        and atom.GetFormalCharge() == 0
        and atom.GetNumRadicalElectrons() == 0
        and atom.GetHybridization() == Chem.HybridizationType.SP3
        and all(bond.GetBondType() == Chem.BondType.SINGLE for bond in atom.GetBonds())
    }
    branches: set[frozenset[int]] = set()
    for bond in molecule.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        ends = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for anchor, start in (ends, ends[::-1]):
            if start not in eligible or _alkyl_decoration(molecule.GetAtomWithIdx(anchor)):
                continue
            component: set[int] = set()
            frontier = [start]
            valid = True
            while frontier:
                index = frontier.pop()
                if index in component:
                    continue
                if index not in eligible:
                    valid = False
                    break
                component.add(index)
                frontier.extend(
                    neighbor.GetIdx()
                    for neighbor in molecule.GetAtomWithIdx(index).GetNeighbors()
                    if not _alkyl_decoration(neighbor)
                    and neighbor.GetIdx() != anchor
                    and neighbor.GetIdx() not in component
                )
            if valid:
                branches.add(frozenset(component))
    maximal = [branch for branch in branches if not any(branch < other for other in branches)]
    return tuple(sorted(tuple(sorted(branch)) for branch in maximal))


def terminal_alkyl_radius(molecule: Any, branch: tuple[int, ...]) -> int:
    """Return the maximum carbon layer from the unique attachment, root at one.

    The branch is the carbon skeleton of a terminal C/H/F tree.
    The external attachment atom is layer zero; only branch carbons are counted.
    Thus ethyl, isopropyl and tert-butyl all have radius two, while propyl has
    radius three. Hydrogens and terminal fluorines do not affect boundaries or distances.
    """
    atoms = set(branch)
    boundary = [index for index in branch
                for neighbor in molecule.GetAtomWithIdx(index).GetNeighbors()
                if not _alkyl_decoration(neighbor) and neighbor.GetIdx() not in atoms]
    if len(boundary) != 1:
        raise ValueError("terminal alkyl branch must have exactly one attachment")
    distances = {boundary[0]: 1}
    frontier = [boundary[0]]
    while frontier:
        index = frontier.pop()
        for neighbor in molecule.GetAtomWithIdx(index).GetNeighbors():
            target = neighbor.GetIdx()
            if target in atoms and target not in distances:
                distances[target] = distances[index] + 1
                frontier.append(target)
    return max(distances.values())


def _unspecified_stereo(molecule: Any) -> bool:
    """Retain the reference's explicit-H/ring and stereo-enumeration checks."""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import (
        EnumerateStereoisomers,
        StereoEnumerationOptions,
    )

    # A large aromatic ring can hide alternating, stereogenic double bonds
    # until reaction enumeration Kekulizes it. Small endocyclic bonds have an
    # intrinsic cis relationship; larger aromatic rings have no such exemption.
    if any(
        len(ring) > 6
        and all(molecule.GetAtomWithIdx(index).GetIsAromatic() for index in ring)
        for ring in molecule.GetRingInfo().AtomRings()
    ):
        return True

    explicit = Chem.AddHs(molecule)
    ranks = list(Chem.CanonicalRankAtoms(explicit, breakTies=False, includeChirality=False))
    rings = explicit.GetRingInfo().AtomRings()
    for bond in explicit.GetBonds():
        if (
            bond.GetBondType() != Chem.BondType.DOUBLE
            or bond.GetStereo() != Chem.BondStereo.STEREONONE
        ):
            continue
        ends = (bond.GetBeginAtom(), bond.GetEndAtom())
        if all(
            atom.IsInRing() and all(len(ring) < 7 for ring in rings if atom.GetIdx() in ring)
            for atom in ends
        ):
            continue
        neighbors = [
            [ranks[n.GetIdx()] for n in atom.GetNeighbors() if n.GetIdx() != other.GetIdx()]
            for atom, other in (ends, ends[::-1])
        ]
        if any(not values for values in neighbors):
            continue
        if any(len(values) == 2 and len(set(values)) == 1 for values in neighbors):
            continue
        return True
    # Existence of a second distinct isomer is the predicate. Unbounded lazy
    # enumeration avoids the reference's random capped sampling of isomers.
    options = StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=0)
    for candidate in (explicit, Chem.RemoveAllHs(explicit)):
        for index, _ in enumerate(EnumerateStereoisomers(candidate, options=options)):
            if index == 1:
                return True
    return False


class SubstrateScreener:
    """Compile queries once, then classify each input independently."""

    def __init__(self, rules: ScreeningRules) -> None:
        from rdkit import Chem

        self.rules = rules
        self.allowed = set(rules.allowed_elements)
        self.ene = Chem.MolFromSmarts(ENE_SMARTS)
        self.alkyne = Chem.MolFromSmarts(ALKYNE_SMARTS)
        self.diene = Chem.MolFromSmarts(DIENE_SMARTS)
        self.benzene = Chem.MolFromSmarts(BENZENE_SMARTS)

    def reactive_sites(self, molecule: Any) -> ScreeningSites:
        """Count distinct bonds and paths on a deterministic canonical Kekule graph.

        All accepted paths are retained; counts use their symmetry classes.
        Counts have no substructure-match cap or automorphism enumeration cap.
        Indices refer to the canonical SMILES round-trip graph, not source rows.
        """
        from rdkit import Chem

        parent = Chem.MolFromSmiles(Chem.MolToSmiles(molecule, isomericSmiles=True))
        matching = Chem.Mol(parent)
        Chem.Kekulize(matching)
        rings = benzene_ring_atoms(matching, self.benzene)
        paths = {min(path, path[::-1]) for path in
                 matching.GetSubstructMatches(self.diene, uniquify=False, maxMatches=0)}
        accepted, blocked = [], []
        for path in sorted(paths):
            reason = diene_site_reason(matching, path, benzene_rings=rings)
            if reason == "accepted":
                accepted.append(path)
            else:
                blocked.append(reason)
        diene_doubles = {tuple(sorted(bond)) for path in accepted
                         for bond in (path[:2], path[2:])}
        ene = {tuple(sorted(bond)) for query in (self.ene, self.alkyne)
               for bond in matching.GetSubstructMatches(query, maxMatches=0)
               if not any(set(bond) <= ring for ring in rings)
               and tuple(sorted(bond)) not in diene_doubles}
        ene_paths, diene_paths = tuple(sorted(ene)), tuple(accepted)
        return ScreeningSites(ene_paths, diene_paths, tuple(blocked),
                              site_equivalence_classes(parent, ene_paths),
                              site_equivalence_classes(parent, diene_paths))

    def evaluate(self, smiles: str) -> ScreeningDecision:
        """Apply every ZINC candidate gate, including specified stereochemistry."""
        return self._evaluate(smiles, require_specified_stereo=True)

    def evaluate_historical_connectivity(self, smiles: str) -> ScreeningDecision:
        """Diagnose non-stereo policy compatibility, never stock eligibility.

        Historical absence of stereo annotation is not a structural coverage
        failure. Remaining predicates still apply, including ring predicates
        that an earlier unspecified-stereo result would otherwise mask.
        """
        return self._evaluate(smiles, require_specified_stereo=False)

    def _evaluate(self, smiles: str, *, require_specified_stereo: bool) -> ScreeningDecision:
        from rdkit import Chem

        def rejected(reason: str) -> ScreeningDecision:
            return ScreeningDecision("", reason, reason)

        if not smiles.strip():
            return rejected("invalid_smiles")
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return rejected("invalid_smiles")
        if any(atom.GetSymbol() not in self.allowed for atom in molecule.GetAtoms()):
            return rejected("disallowed_element")
        if sum(atom.GetFormalCharge() for atom in molecule.GetAtoms()) != 0:
            return rejected("net_charge")
        if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
            return rejected("radical")
        sites = self.reactive_sites(molecule)
        ne, nd = sites.ene_site_count, sites.diene_site_count
        if not ne and not nd:
            return rejected("no_reactive_substructure")
        if ne > self.rules.max_ene_sites:
            return ScreeningDecision("", "too_many_ene_sites", "too_many_ene_sites",
                                     ene_site_count=ne, diene_site_count=nd)
        if nd > self.rules.max_diene_sites:
            return ScreeningDecision("", "too_many_diene_sites", "too_many_diene_sites",
                                     ene_site_count=ne, diene_site_count=nd)
        if ne + nd > self.rules.max_total_sites:
            return ScreeningDecision("", "too_many_total_sites", "too_many_total_sites",
                                     ene_site_count=ne, diene_site_count=nd)
        branches = terminal_alkyl_branches(molecule)
        oversized = tuple(
            branch for branch in branches
            if terminal_alkyl_radius(molecule, branch) > self.rules.max_alkyl_radius
        )
        if oversized:
            return ScreeningDecision("", "long_terminal_alkyl", "long_terminal_alkyl", oversized)
        if require_specified_stereo and _unspecified_stereo(molecule):
            return rejected("unspecified_stereo")
        if multi_ring_atom_count(molecule) > self.rules.max_multi_ring_atoms:
            return rejected("too_many_multi_ring_atoms")
        if rotatable_bond_count(molecule) > self.rules.max_rotatable_bonds:
            return rejected("too_many_rotatable_bonds")
        if bridgehead_atom_count(molecule) > self.rules.max_bridgehead_atoms:
            return rejected("too_many_bridgehead_atoms")
        if self.rules.exclude_ring_ee_dienes and has_ring_ee_diene(molecule):
            return rejected("ring_ee_diene")
        ene_reason = "classified_as_diene" if nd else "accepted"
        diene_reason = "accepted" if nd else "no_reactive_substructure"
        if not nd and "constrained_endocyclic_exocyclic_diene" in sites.blocked_diene_reasons:
            diene_reason = "constrained_endocyclic_exocyclic_diene"
        return ScreeningDecision(
            Chem.MolToSmiles(molecule, isomericSmiles=True),
            ene_reason,
            diene_reason,
            branches,
            ne,
            nd,
        )
