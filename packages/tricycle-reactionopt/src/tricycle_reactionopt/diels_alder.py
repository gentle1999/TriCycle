"""Enumerate primary DA adducts at the same accepted sites as stock screening."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from tricycle_core.errors import InvalidRequestError

from .da_stereo import constraints_hold, site_stereo_constraints
from .models import DielsAlderEnumerationRequest, DielsAlderSubstratePair
from .screening_rules import ScreeningRules, SubstrateScreener

ENUMERATION_VERSION = "tricycle.reactionopt/da-candidates-v2"
_CANDIDATE_FIELDS = (
    "reaction_id",
    "pair_id",
    "ene_id",
    "diene_id",
    "ene_smiles",
    "diene_smiles",
    "product_id",
    "product_smiles",
    "mapped_reaction_smiles",
    "stereochemistry",
    "enumeration_complete",
    "ene_site_atom_maps",
    "diene_site_atom_maps",
    "ene_bond_order",
)
_SOURCE_MAP_PROPERTY = "_tricycle_source_atom_map"


@dataclass(frozen=True, slots=True)
class DielsAlderEnumeration:
    candidates: tuple[dict[str, Any], ...]
    substrate_pair_count: int
    complete: bool
    pair_audits: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ENUMERATION_VERSION,
            "site_policy_version": ScreeningRules().version,
            "candidate_count": len(self.candidates),
            "substrate_pair_count": self.substrate_pair_count,
            "complete": self.complete,
            "candidates": [dict(row) for row in self.candidates],
            "pair_audits": [dict(row) for row in self.pair_audits],
        }


def _chem() -> Any:
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise InvalidRequestError("Diels–Alder enumeration requires RDKit") from exc
    return Chem


@lru_cache(maxsize=1)
def _site_screener() -> SubstrateScreener:
    return SubstrateScreener(ScreeningRules())


@lru_cache(maxsize=1)
def _flippable_atom_queries() -> tuple[Any, ...]:
    """Centers treated as rapidly inverting and left unmarked in products."""

    Chem = _chem()
    patterns = (
        r"[#8,#16,#34;X3;v3;+1]",
        r"[#7,#15,#33;X3;v3;+0]",
        r"[#9,#17,#35,#53;X3;v3;+2]",
    )
    queries = tuple(Chem.MolFromSmarts(pattern) for pattern in patterns)
    if any(query is None for query in queries):
        raise RuntimeError("could not compile flippable-atom SMARTS")
    return queries


def _flippable_atom_indices(molecule: Any) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                match[0]
                for query in _flippable_atom_queries()
                for match in molecule.GetSubstructMatches(query, uniquify=True)
            }
        )
    )


def _freeze_flippable_stereo_for_enumeration(molecule: Any, atom_indices: tuple[int, ...]) -> None:
    """Keep labile centers out of RDKit's unspecified-stereo enumeration."""

    Chem = _chem()
    for atom_index in atom_indices:
        atom = molecule.GetAtomWithIdx(atom_index)
        if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)


def _clear_flippable_stereo(molecule: Any, atom_indices: tuple[int, ...]) -> None:
    Chem = _chem()
    for atom_index in atom_indices:
        atom = molecule.GetAtomWithIdx(atom_index)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)


def _smiles(molecule: Any, *, mapped: bool) -> str:
    Chem = _chem()
    working = Chem.Mol(molecule)
    if mapped:
        for atom in working.GetAtoms():
            if atom.HasProp(_SOURCE_MAP_PROPERTY):
                atom.SetAtomMapNum(atom.GetIntProp(_SOURCE_MAP_PROPERTY))
        map_numbers = [atom.GetAtomMapNum() for atom in working.GetAtoms()]
        if any(number < 1 for number in map_numbers) or len(set(map_numbers)) != len(map_numbers):
            raise InvalidRequestError(
                "mapped reaction SMILES must assign one unique map number to every atom"
            )
    else:
        for atom in working.GetAtoms():
            atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(working, canonical=True, isomericSmiles=True)


def _parse_substrate(smiles: str, role: str, map_offset: int) -> tuple[Any, Any]:
    Chem = _chem()
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or not molecule.GetNumAtoms():
        raise InvalidRequestError(f"could not parse {role}_smiles")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    # reactive_sites indices are explicitly on this same canonical round-trip graph.
    parent = Chem.MolFromSmiles(Chem.MolToSmiles(molecule, isomericSmiles=True))
    sites = _site_screener().reactive_sites(parent)
    counts = sites.ene_site_count, sites.diene_site_count
    expected = (1, 0) if role == "ene" else (0, 1)
    if counts != expected:
        raise InvalidRequestError(
            f"{role} requires site classes {expected} under {ScreeningRules().version}; got {counts}"
        )
    # Freeze the screening Kekule assignment before adding H. Kekulizing
    # again after AddHs can choose another resonance form and move the sites.
    Chem.Kekulize(parent, clearAromaticFlags=True)
    explicit = Chem.AddHs(parent)
    for atom in explicit.GetAtoms():
        atom.SetIntProp(_SOURCE_MAP_PROPERTY, map_offset + atom.GetIdx() + 1)
    return explicit, sites


def _make_adduct(
    ene: Any, diene: Any, ene_path: tuple[int, ...], diene_path: tuple[int, ...]
) -> tuple[Any, tuple[int, ...]]:
    Chem = _chem()
    offset = ene.GetNumAtoms()
    e0, e1 = ene_path
    d0, d1, d2, d3 = (i + offset for i in diene_path)
    graph = Chem.RWMol(Chem.CombineMols(ene, diene))
    if tuple(
        graph.GetBondBetweenAtoms(a, b).GetBondTypeAsDouble()
        for a, b in ((d0, d1), (d1, d2), (d2, d3))
    ) != (2, 1, 2):
        raise InvalidRequestError("Diene editing graph differs from accepted screening Kekule path")
    ene_order = int(graph.GetBondBetweenAtoms(e0, e1).GetBondTypeAsDouble())
    if ene_order not in (2, 3):
        raise InvalidRequestError("Accepted ene site must be a double bond or C≡C")
    changes = [(e0, e1, ene_order - 1), (d0, d1, 1), (d1, d2, 2), (d2, d3, 1)]
    types = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE}
    for a, b, order in changes:
        bond = graph.GetBondBetweenAtoms(a, b)
        bond.SetBondType(types[order])
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        bond.SetBondDir(Chem.BondDir.NONE)
    graph.AddBond(e0, d0, Chem.BondType.SINGLE)
    graph.AddBond(e1, d3, Chem.BondType.SINGLE)
    product = graph.GetMol()
    # Existing E/Z information is carried by bond stereo references. Discard
    # directional drawing annotations and regenerate them for surviving alkenes.
    for bond in product.GetBonds():
        if bond.GetBondDir() in (Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT):
            bond.SetBondDir(Chem.BondDir.NONE)
    Chem.SanitizeMol(product)
    Chem.SetDoubleBondNeighborDirections(product)
    Chem.AssignStereochemistry(product, cleanIt=True, force=True)
    return product, (e0, e1, d3, d2, d1, d0)


def _enumerate_pair(
    pair: DielsAlderSubstratePair, request: DielsAlderEnumerationRequest
) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
    Chem = _chem()
    from rdkit.Chem.EnumerateStereoisomers import (
        EnumerateStereoisomers,
        GetStereoisomerCount,
        StereoEnumerationOptions,
    )

    ene, ene_sites = _parse_substrate(pair.ene_smiles, "ene", 0)
    diene, diene_sites = _parse_substrate(pair.diene_smiles, "diene", ene.GetNumAtoms())
    # Every raw accepted path is visited, including symmetry-equivalent paths.
    # Both end-to-end connections are tried before final stereo-aware deduplication.
    pathways = [
        (ep, dp) for ep in ene_sites.ene for path in diene_sites.diene for dp in (path, path[::-1])
    ]
    total = len(pathways)
    if request.max_products_per_pair is not None:
        pathways = pathways[: request.max_products_per_pair]
    complete = len(pathways) == total
    audit = {
        "pair_id": pair.pair_id,
        "ene_site_classes": ene_sites.ene_site_count,
        "diene_site_classes": diene_sites.diene_site_count,
        "ene_raw_sites": len(ene_sites.ene),
        "diene_raw_sites": len(diene_sites.diene),
        "pathways_expected": total,
        "pathways_visited": 0,
        "pathways": [],
    }
    products = {}
    for ep, dp in pathways:
        product, ring = _make_adduct(ene, diene, ep, dp)
        constraints = site_stereo_constraints(ene, diene, ep, dp)
        flippable = _flippable_atom_indices(product)
        _freeze_flippable_stereo_for_enumeration(product, flippable)
        options = StereoEnumerationOptions(
            tryEmbedding=False, onlyUnassigned=True, unique=False, maxIsomers=0
        )
        expected_assignments = GetStereoisomerCount(product, options=options)
        attempts = kept = 0
        path_complete = True
        for isomer in EnumerateStereoisomers(product, options=options):
            if (
                request.max_isomers_per_product is not None
                and attempts >= request.max_isomers_per_product
            ):
                complete = path_complete = False
                break
            attempts += 1
            _clear_flippable_stereo(isomer, flippable)
            Chem.AssignStereochemistry(isomer, cleanIt=True, force=True)
            if request.stereochemistry == "reactant-constrained" and not constraints_hold(
                isomer, ring, constraints
            ):
                continue
            kept += 1
            identity = _smiles(isomer, mapped=False)
            products.setdefault(identity, (_smiles(isomer, mapped=True), ep, dp))
        if path_complete and attempts != expected_assignments:
            raise InvalidRequestError(
                "Stereo assignment traversal ended before the full finite space"
            )
        audit["pathways_visited"] += 1
        audit["pathways"].append(
            {
                "ene_atoms": list(ep),
                "diene_atoms": list(dp),
                "ene_bond_order": int(ene.GetBondBetweenAtoms(*ep).GetBondTypeAsDouble()),
                "stereo_assignments_expected": expected_assignments,
                "stereo_assignments_visited": attempts,
                "stereo_assignments_retained": kept,
                "complete": path_complete,
            }
        )
    if not products and complete:
        raise InvalidRequestError(f"No stereo-compatible adduct for substrate pair {pair.pair_id}")
    mapped_reactants = f"{_smiles(ene, mapped=True)}.{_smiles(diene, mapped=True)}"
    rows = []
    for product_id, identity in enumerate(sorted(products)):
        mapped_product, ep, dp = products[identity]
        reaction = f"{mapped_reactants}>>{mapped_product}"
        reaction_id = hashlib.sha256(f"{pair.pair_id}\0{reaction}".encode()).hexdigest()[:16]
        rows.append(
            {
                "reaction_id": "da-" + reaction_id,
                "pair_id": pair.pair_id,
                "ene_id": str(pair.ene_id),
                "diene_id": str(pair.diene_id),
                "ene_smiles": pair.ene_smiles,
                "diene_smiles": pair.diene_smiles,
                "product_id": product_id,
                "product_smiles": identity,
                "mapped_reaction_smiles": reaction,
                "stereochemistry": request.stereochemistry,
                "enumeration_complete": complete,
                "ene_site_atom_maps": ";".join(
                    str(ene.GetAtomWithIdx(i).GetIntProp(_SOURCE_MAP_PROPERTY)) for i in ep
                ),
                "diene_site_atom_maps": ";".join(
                    str(diene.GetAtomWithIdx(i).GetIntProp(_SOURCE_MAP_PROPERTY)) for i in dp
                ),
                "ene_bond_order": int(ene.GetBondBetweenAtoms(*ep).GetBondTypeAsDouble()),
            }
        )
    audit.update(complete=complete, unique_products=len(rows))
    return rows, complete, audit


def enumerate_diels_alder_reactions(request: DielsAlderEnumerationRequest) -> DielsAlderEnumeration:
    candidates, audits = [], []
    complete = True
    for pair in request.pairs:
        rows, finished, audit = _enumerate_pair(pair, request)
        candidates.extend(rows)
        audits.append(audit)
        complete = complete and finished
    return DielsAlderEnumeration(tuple(candidates), len(request.pairs), complete, tuple(audits))


def write_mapped_reaction_csv(
    candidates: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    destination: Path,
) -> Path:
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_CANDIDATE_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(candidates)
    except FileExistsError as exc:
        raise InvalidRequestError(
            f"refusing to overwrite mapped reaction list: {destination}"
        ) from exc
    return destination


def mapped_reaction_csv_fields() -> tuple[str, ...]:
    return _CANDIDATE_FIELDS


def write_enumeration_audit(
    enumeration: DielsAlderEnumeration, request: DielsAlderEnumerationRequest, destination: Path
) -> Path:
    """Persist traversal evidence independently of product deduplication."""
    from rdkit import rdBase

    from . import da_stereo, screening_rules

    modules = [Path(__file__), Path(screening_rules.__file__), Path(da_stereo.__file__)]
    payload = {
        "schema_version": ENUMERATION_VERSION,
        "site_policy_version": ScreeningRules().version,
        "rdkit_version": rdBase.rdkitVersion,
        "request": request.to_dict(),
        "complete": enumeration.complete,
        "candidate_count": len(enumeration.candidates),
        "pair_audits": enumeration.pair_audits,
        "code_bindings": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in modules},
        "scope": "Primary atom-conserving [4+2] adducts at admitted sites; existing invertible-atom policy; no physical-reactivity guarantee",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    return destination
