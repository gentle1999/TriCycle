"""Site-bound structural classes for already admitted DA stereoisomers."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from itertools import product
from typing import Any

from .screening_rules import ScreeningRules, SubstrateScreener

CLASS_VERSION = 'da-structural-classes-v2'
ENE_RINGS = ('acyclic', 'endocyclic', 'exocyclic', 'inter_ring')
DIENE_RINGS = ('000', '001', '010', '011', '101', '111')

# Atom 99 is the selected site atom; all remaining query atoms are outside it.
LOCAL_SMARTS = {
    'carbonyl': ('[*:99]-[CX3](=O)', 'O'),
    'aldehyde': ('[*:99]-[CX3H1](=O)', 'O'),
    'ketone': ('[*:99]-[CX3](=O)[#6]', 'O'),
    'carboxylic_acid': ('[*:99]-[CX3](=O)[OX2H1]', 'O'),
    'ester': ('[*:99]-[CX3](=O)[OX2H0][#6]', 'O'),
    'amide': ('[*:99]-[CX3](=O)[NX3]', 'ON'),
    'nitrile': ('[*:99]-[#6]#[#7]', 'N'),
    'nitro': ('[*:99]-[N+](=O)[O-]', 'NO'),
    'sulfonyl': ('[*:99]-[SX4](=O)(=O)', 'SO'),
    'phosphoryl': ('[*:99]-[P](=O)', 'PO'),
    'oxygen_attached': ('[*:99]-[OX2]', 'O'),
    'hydroxy': ('[*:99]-[OX2H1]', 'O'),
    'acyloxy': ('[*:99]-[OX2]-[CX3](=O)', 'O'),
    'ether': ('[*:99]-[OX2H0]-[#6;!$([#6]=O)]', 'O'),
    'nitrogen_attached': ('[*:99]-[#7]', 'N'),
    'acylated_nitrogen': ('[*:99]-[#7]-[CX3](=O)', 'NO'),
    'sulfur_attached': ('[*:99]-[#16]', 'S'),
    'thiol': ('[*:99]-[SX2H1]', 'S'),
    'thioether': ('[*:99]-[SX2H0]-[#6]', 'S'),
    'sulfinyl': ('[*:99]-[SX3](=O)', 'SO'),
    'halogen_attached': ('[*:99]-[F,Cl]', ''),
    'aromatic_attached': ('[*:99]-[a]', ''),
    'conjugated_extension': ('[*:99]-[#6,#7]=[#6,#7]', ''),
    'sp3_carbon_attached': ('[*:99]-[C^3]', 'C'),
    'methyl': ('[*:99]-[CH3]', 'C'),
    'ethyl': ('[*:99]-[CH2]-[CH3]', 'C'),
    'isopropyl': ('[*:99]-[CH]([CH3])[CH3]', 'C'),
    'tert_butyl': ('[*:99]-[C]([CH3])([CH3])[CH3]', 'C'),
}
FAMILY_SMARTS = {
    'maleimide': '[#6:1]1=[#6:2][CX3](=O)[NX3][CX3]1=O',
    'maleic_anhydride': '[#6:1]1=[#6:2][CX3](=O)[OX2][CX3]1=O',
    'cyclopentadiene': '[#6:1]1=[#6:2]-[#6:3]=[#6:4]-[#6]1',
    'cyclohexadiene': '[#6:1]1=[#6:2]-[#6:3]=[#6:4]-[#6]-[#6]1',
    'furan': '[#6:1]1=[#6:2]-[#6:3]=[#6:4]-[#8]1',
    'thiophene': '[#6:1]1=[#6:2]-[#6:3]=[#6:4]-[#16]1',
}


def _profiles(role: str) -> list[tuple[str, tuple[int, ...]]]:
    profiles = set()
    if role == 'ene':
        for kind, left, right in [('CC_double', 2, 2), ('CN_double', 2, 1),
                                  ('NN_double', 1, 1), ('CC_triple', 1, 1)]:
            for values in product(range(left + 1), range(right + 1)):
                profiles.add((kind, values if kind == 'CN_double' else min(values, values[::-1])))
    elif role == 'diene':
        for types in product('CN', repeat=4):
            limits = [(2 if i in (0, 3) else 1) if atom == 'C'
                      else (1 if i in (0, 3) else 0) for i, atom in enumerate(types)]
            for values in product(*(range(limit + 1) for limit in limits)):
                profiles.add(min((''.join(types), values), (''.join(types[::-1]), values[::-1])))
    else:
        raise ValueError('role must be ene or diene')
    return sorted(profiles)


def class_id(role: str, center: str, substitution: tuple[int, ...], ring: str) -> str:
    return f'{role.upper()}_{center}_S{"".join(map(str, substitution))}_{ring}'


def class_catalog() -> list[dict[str, Any]]:
    """The declared Cartesian catalog includes chemically impossible empty cells."""
    return [{'class_id': class_id(role, center, values, ring), 'role': role,
             'center_type': center, 'substitution_counts': list(values),
             'substitution_total': sum(values), 'ring_topology': ring}
            for role, rings in [('ene', ENE_RINGS), ('diene', DIENE_RINGS)]
            for center, values in _profiles(role) for ring in rings]


def _distance(mol: Any, start: int, stop: int, *, forbidden: set[int],
              excluded_edge: frozenset[int] = frozenset()) -> int | None:
    queue = deque([(start, 0)])
    seen = {start, *forbidden}
    while queue:
        index, distance = queue.popleft()
        if index == stop:
            return distance
        for atom in mol.GetAtomWithIdx(index).GetNeighbors():
            other = atom.GetIdx()
            if other not in seen and frozenset((index, other)) != excluded_edge:
                seen.add(other)
                queue.append((other, distance + 1))
    return None


@dataclass(frozen=True)
class SubstrateClass:
    class_id: str
    center_type: str
    substitution_counts: tuple[int, ...]
    substitution_total: int
    extra_substitution_counts: tuple[int, ...]
    extra_substitution_total: int
    ring_topology: str
    oriented_ring_bonds: str
    core_atoms: tuple[int, ...]
    equivalent_raw_sites: int
    aromatic_core: bool
    cumulated_core: bool
    reactive_bond_min_ring_sizes: tuple[int | None, ...]
    common_diene_ring_size: int | None
    site_ring_system_elements: tuple[str, ...]
    ring_system_tags: tuple[str, ...]
    remote_ring_extra_connections: int
    local_functional_tags: tuple[str, ...]
    chemical_family_tags: tuple[str, ...]
    site_bond_stereo: tuple[str, ...]
    specified_atom_stereo: tuple[tuple[int, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SubstrateClassifier:
    """Classify existing accepted sites without modifying chemical admission."""

    def __init__(self, rules: ScreeningRules | None = None) -> None:
        from rdkit import Chem

        self.screener = SubstrateScreener(rules or ScreeningRules())
        self.catalog = {row['class_id'] for row in class_catalog()}
        self.local = [(name, Chem.MolFromSmarts(smarts), set(elements))
                      for name, (smarts, elements) in LOCAL_SMARTS.items()]
        self.families = [(name, Chem.MolFromSmarts(smarts)) for name, smarts in FAMILY_SMARTS.items()]
        if any(query is None for _, query, _ in self.local) or any(q is None for _, q in self.families):
            raise ValueError('Invalid classification SMARTS')

    def _primary(self, mol: Any, path: tuple[int, ...], role: str) -> tuple:
        from rdkit import Chem

        core = set(path)
        types = ''.join(mol.GetAtomWithIdx(i).GetSymbol() for i in path)
        values = tuple(sum(n.GetAtomicNum() != 1 and n.GetIdx() not in core
                           for n in mol.GetAtomWithIdx(i).GetNeighbors()) for i in path)
        mask = ''.join('1' if mol.GetBondBetweenAtoms(a, b).IsInRing() else '0'
                       for a, b in zip(path[:-1], path[1:], strict=True))
        types, values, mask, path = min((types, values, mask, path),
                                        (types[::-1], values[::-1], mask[::-1], path[::-1]))
        if role == 'ene':
            bond = mol.GetBondBetweenAtoms(*path)
            center = types + ('_triple' if bond.GetBondType() == Chem.BondType.TRIPLE else '_double')
            ends = sum(mol.GetAtomWithIdx(i).IsInRing() for i in path)
            ring = 'endocyclic' if mask == '1' else ('acyclic', 'exocyclic', 'inter_ring')[ends]
        else:
            center, ring = types, min(mask, mask[::-1])
        identifier = class_id(role, center, values, ring)
        if identifier not in self.catalog:
            raise ValueError(f'Site is outside the declared catalog: {identifier}')
        return identifier, center, values, ring, mask, path

    def classify(self, smiles: str, role: str) -> SubstrateClass:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors

        if role not in ('ene', 'diene'):
            raise ValueError('role must be ene or diene')
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError('Invalid molecular graph')
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=True))
        sites = self.screener.reactive_sites(mol)
        expected = (1, 0) if role == 'ene' else (0, 1)
        if (sites.ene_site_count, sites.diene_site_count) != expected:
            raise ValueError('Classification requires exactly one admitted class in the requested role')
        matching = Chem.Mol(mol)
        Chem.Kekulize(matching)
        raw = sites.ene if role == 'ene' else sites.diene
        primaries = [self._primary(matching, p, role) for p in raw]
        if len({p[0] for p in primaries}) != 1:
            raise ValueError('Symmetry-equivalent sites disagree on their structural class')
        identifier, center, values, ring, mask, path = min(primaries)
        core = set(path)
        extra = tuple(sum(n.GetAtomicNum() != 1 and n.GetIdx() not in core
                          and not mol.GetBondBetweenAtoms(i, n.GetIdx()).IsInRing()
                          for n in mol.GetAtomWithIdx(i).GetNeighbors()) for i in path)
        edges = list(zip(path[:-1], path[1:], strict=True))
        sizes = tuple((_distance(mol, a, b, forbidden=set(), excluded_edge=frozenset((a, b))) + 1)
                      if mol.GetBondBetweenAtoms(a, b).IsInRing() else None for a, b in edges)
        common = None
        if role == 'diene' and mask == '111':
            distance = _distance(mol, path[0], path[-1], forbidden=set(path[1:-1]))
            common = distance + 3 if distance is not None else None
        ring_atoms = {i for i in core if mol.GetAtomWithIdx(i).IsInRing()}
        frontier = list(ring_atoms)
        while frontier:
            i = frontier.pop()
            for bond in mol.GetAtomWithIdx(i).GetBonds():
                other = bond.GetOtherAtomIdx(i)
                if bond.IsInRing() and other not in ring_atoms:
                    ring_atoms.add(other)
                    frontier.append(other)
        tags = set()
        if ring_atoms:
            spiro: list[int] = []
            bridge: list[int] = []
            rdMolDescriptors.CalcNumSpiroAtoms(mol, spiro)
            rdMolDescriptors.CalcNumBridgeheadAtoms(mol, bridge)
            if ring_atoms.intersection(spiro):
                tags.add('spiro')
            if ring_atoms.intersection(bridge):
                tags.add('bridged')
            rings = [set(r) for r in mol.GetRingInfo().AtomRings() if ring_atoms.intersection(r)]
            if any(len(a & b) == 2 and any(mol.GetBondBetweenAtoms(i, j) is not None
                                         for i in a & b for j in a & b if i != j)
                   for k, a in enumerate(rings) for b in rings[k + 1:]):
                tags.add('fused')
            if len(rings) == 1:
                tags.add('monocyclic')
            if role == 'diene' and mask == '111' and common is None:
                tags.add('no_common_core_cycle')
        remote = sum(n.GetAtomicNum() != 1 and n.GetIdx() not in ring_atoms | core
                     for i in ring_atoms - core for n in mol.GetAtomWithIdx(i).GetNeighbors())
        elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
        local = []
        for name, query, required in self.local:
            if not required <= elements:
                continue
            if any(match[0] in core and not core.intersection(match[1:])
                   for match in mol.GetSubstructMatches(query, maxMatches=0)):
                local.append(name)
        aromatic_roots = {n.GetIdx() for i in core for n in mol.GetAtomWithIdx(i).GetNeighbors()
                          if n.GetIdx() not in core and n.GetIsAromatic()}
        for root in aromatic_roots:
            aromatic = {root}
            todo = [root]
            while todo:
                current = todo.pop()
                for bond in mol.GetAtomWithIdx(current).GetBonds():
                    other = bond.GetOtherAtomIdx(current)
                    if bond.GetIsAromatic() and other not in core | aromatic:
                        aromatic.add(other)
                        todo.append(other)
            label = ('heteroaromatic_ring_attached' if any(
                mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in aromatic)
                else 'carbon_aromatic_ring_attached')
            if label not in local:
                local.append(label)
        families = []
        for name, query in self.families:
            mapped = [atom.GetIdx() for atom in query.GetAtoms() if atom.GetAtomMapNum()]
            if len(mapped) != len(core):
                continue
            if any({match[i] for i in mapped} == core
                   for match in matching.GetSubstructMatches(query, maxMatches=0)):
                families.append(name)
        if not families:
            families.append('other_' + role + '_family')
        if local:
            families.extend(name + '_substituted' for name in local)
        cumulated = any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtomIdx(i) not in core
                        for i in path for b in matching.GetAtomWithIdx(i).GetBonds())
        reacting_edges = edges if role == 'ene' else [edges[0], edges[-1]]
        stereo = tuple(str(mol.GetBondBetweenAtoms(a, b).GetStereo()) for a, b in reacting_edges)
        atom_stereo = tuple((a.GetIdx(), a.GetProp('_CIPCode') if a.HasProp('_CIPCode')
                             else str(a.GetChiralTag())) for a in mol.GetAtoms()
                            if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)
        return SubstrateClass(identifier, center, values, sum(values), extra, sum(extra), ring, mask,
                              path, len(raw), any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in path),
                              cumulated, sizes, common,
                              tuple(sorted({mol.GetAtomWithIdx(i).GetSymbol() for i in ring_atoms})),
                              tuple(sorted(tags)), remote, tuple(sorted(local)), tuple(sorted(families)),
                              stereo, atom_stereo)
