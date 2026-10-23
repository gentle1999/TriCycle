"""Graph predicates for the project-defined Diels–Alder substrate space."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from tricycle_core.errors import InvalidRequestError

ENE_SMARTS = "[#6+0,#7+0]=[#6+0,#7+0]"
ALKYNE_SMARTS = "[#6+0]#[#6+0]"
DIENE_SMARTS = "[#6+0,#7+0]=[#6+0,#7+0]-[#6+0,#7+0]=[#6+0,#7+0]"


@dataclass(frozen=True)
class ScreeningRules:
    """Versioned acceptance policy; no atom-count or symmetry limits."""

    version: str = "da-substrates-v3"
    allowed_elements: tuple[str, ...] = ("C", "H", "O", "N", "F", "Cl", "S", "P")
    max_alkyl_carbons: int = 2

    def __post_init__(self) -> None:
        if self.version != "da-substrates-v3":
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
        if type(self.max_alkyl_carbons) is not int or self.max_alkyl_carbons < 0:
            raise InvalidRequestError("max_alkyl_carbons must be a nonnegative integer")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ScreeningRules:
        unknown = set(value) - {"version", "allowed_elements", "max_alkyl_carbons"}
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


def diene_site_reason(molecule: Any, path: tuple[int, ...]) -> str:
    """Classify one matched C/N double-single-double path in either direction.

    The approved topology gate blocks a ring central bond with exactly one
    ring flanking double bond (the D endocyclic/exocyclic example). It does
    not inspect unrelated rings or establish reaction feasibility. Callers
    supply a four-atom match of DIENE_SMARTS on a Kekule molecular graph.
    """
    left, central, right = (
        molecule.GetBondBetweenAtoms(a, b) for a, b in zip(path[:-1], path[1:], strict=True)
    )
    if central.IsInRing() and left.IsInRing() != right.IsInRing():
        return "constrained_endocyclic_exocyclic_diene"
    return "accepted"


def terminal_alkyl_branches(molecule: Any) -> tuple[tuple[int, ...], ...]:
    """Find maximal saturated, acyclic C/H branches with one external bond.

    Two-ended linkers and components attached to a functional group at both
    ends have multiple boundary bonds and are not terminal alkyl substituents.
    Atom indices refer to the original parsed molecule, without explicit Hs.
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
            if start not in eligible or molecule.GetAtomWithIdx(anchor).GetAtomicNum() == 1:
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
                    if neighbor.GetAtomicNum() != 1
                    and neighbor.GetIdx() != anchor
                    and neighbor.GetIdx() not in component
                )
            if valid:
                branches.add(frozenset(component))
    maximal = [branch for branch in branches if not any(branch < other for other in branches)]
    return tuple(sorted(tuple(sorted(branch)) for branch in maximal))


def _unspecified_stereo(molecule: Any) -> bool:
    """Retain the reference's explicit-H/ring and stereo-enumeration checks."""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import (
        EnumerateStereoisomers,
        StereoEnumerationOptions,
    )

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
        matching = Chem.Mol(molecule)
        Chem.Kekulize(matching)
        ene_matches = matching.GetSubstructMatches(self.ene) + matching.GetSubstructMatches(self.alkyne)
        diene_matches = matching.GetSubstructMatches(self.diene)
        if not ene_matches and not diene_matches:
            return rejected("no_reactive_substructure")
        branches = terminal_alkyl_branches(molecule)
        oversized = tuple(
            branch for branch in branches if len(branch) > self.rules.max_alkyl_carbons
        )
        if oversized:
            return ScreeningDecision("", "long_terminal_alkyl", "long_terminal_alkyl", oversized)
        if require_specified_stereo and _unspecified_stereo(molecule):
            return rejected("unspecified_stereo")
        ene_reason = "accepted" if ene_matches else "no_reactive_substructure"
        diene_reason = "accepted" if diene_matches else "no_reactive_substructure"
        # A blocked site never vetoes another accepted site in the molecule.
        if diene_matches and all(
            diene_site_reason(matching, match) != "accepted" for match in diene_matches
        ):
            diene_reason = "constrained_endocyclic_exocyclic_diene"
        return ScreeningDecision(
            Chem.MolToSmiles(molecule, isomericSmiles=True),
            ene_reason,
            diene_reason,
            branches,
        )
