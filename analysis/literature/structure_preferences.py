"""Describe historical substrate coverage and audit the current ZINC rulebook.

This retrospective analysis does not alter runtime screening, nominate reactions,
or treat molecular motif presence as an assigned reacting site.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tomllib
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from .paper_report import identifiers, parent_identifier
from .projections import dump, load, sha256, write_csv

# Presence anywhere in the source molecule, not a reacting-center assignment.
MOTIFS = {
    'maleimide': 'O=C1NC(=O)C=C1',
    'maleic_anhydride': 'O=C1OC(=O)C=C1',
    'carbonyl_conjugated_CC': '[C;!a]=[C;!a]-[C](=[O])',
    'cyano_conjugated_CC': '[C;!a]=[C;!a]-[C]#[N]',
    'vinyl_sulfone': '[C;!a]=[C;!a]-[S](=[O])(=[O])',
    'vinyl_nitro': '[C;!a]=[C;!a]-[N+](=[O])[O-]',
    'styrenyl_CC': '[C;!a]=[C;!a]-[c]',
    'vinyl_ether': '[C;!a]=[C;!a]-[O;X2]',
    'enamine': '[C;!a]=[C;!a]-[N;X3]',
    'terminal_CC': '[CH2;!a]=[C;!a]',
    'imine': '[C;!a]=[N;!a]',
    'carbonyl': '[C]=[O]',
    'nitroso': '[N]=[O]',
    'thiocarbonyl': '[C]=[S]',
    'nitrile': '[C]#[N]',
    'carbon_carbon_triple': '[C]#[C]',
    'nonaromatic_carbon_diene': '[C;!a]=[C;!a]-[C;!a]=[C;!a]',
    'cyclopentadiene': '[C;R]1[C;R]=[C;R][C;R]=[C;R]1',
    'furan': 'o1cccc1',
    'thiophene': 's1cccc1',
    'pyrrole': '[nH,n]1cccc1',
    'tetrazine_1245': 'n1ncnnc1',
    'triazine_123': 'n1nnccc1',
    'anthracene': 'c1ccc2cc3ccccc3cc2c1',
    'naphthalene': 'c1ccc2ccccc2c1',
    'benzene_ring': 'c1ccccc1',
    'norbornene_like': 'C1=CC2CCC1C2',
    'cyclopropene': 'C1=CC1',
    'cyclobutene': 'C1=CCC1',
    'sulfone': '[S](=[O])(=[O])',
    'nitro': '[N+](=[O])[O-]',
    'phosphorus': '[#15]',
    'tert_butoxy': '[O]-[C;X4]([CH3])([CH3])[CH3]',
    'tert_butoxycarbonyl': '[C](=[O])[O]-[C;X4]([CH3])([CH3])[CH3]',
}


@cache
def queries() -> dict:
    result = {name: Chem.MolFromSmarts(smarts) for name, smarts in MOTIFS.items()}
    if any(value is None for value in result.values()):
        raise ValueError('Invalid motif SMARTS')
    return result


def molecular_features(smiles: str, screener) -> dict:
    from tricycle_reactionopt.screening_rules import (
        diene_site_reason,
        terminal_alkyl_branches,
        terminal_alkyl_radius,
    )

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Historical canonical molecular graph failed parsing')
    flags = {name: mol.HasSubstructMatch(query) for name, query in queries().items()}
    cc_bonds = [bond for bond in mol.GetBonds() if bond.GetBondType() == Chem.BondType.DOUBLE
                and all(atom.GetAtomicNum() == 6 and not atom.GetIsAromatic()
                        for atom in (bond.GetBeginAtom(), bond.GetEndAtom()))]
    cn_bonds = [bond for bond in mol.GetBonds() if bond.GetBondType() == Chem.BondType.DOUBLE
                and all(atom.GetAtomicNum() in (6, 7) and not atom.GetIsAromatic()
                        for atom in (bond.GetBeginAtom(), bond.GetEndAtom()))]
    heterodiene = Chem.MolFromSmarts('[C,N,O,S;!a]=[C,N,O,S;!a]-[C,N,O,S;!a]=[C,N,O,S;!a]')
    flags['nonaromatic_heterodiene'] = any(
        any(mol.GetAtomWithIdx(index).GetAtomicNum() != 6 for index in match)
        for match in mol.GetSubstructMatches(heterodiene)
    )
    rings = mol.GetRingInfo().AtomRings()
    flags['eight_membered_ring_CC'] = any(
        len(ring) == 8 and any(bond.GetBeginAtomIdx() in ring and bond.GetEndAtomIdx() in ring
                              for bond in cc_bonds) for ring in rings
    )
    flags['cyclic_nonaromatic_CC'] = any(bond.IsInRing() for bond in cc_bonds)
    flags['acyclic_nonaromatic_CC'] = any(not bond.IsInRing() for bond in cc_bonds)
    flags['multiple_nonaromatic_CC'] = len(cc_bonds) > 1
    flags['tri_or_tetrasubstituted_CC_present'] = any(
        sum(sum(neighbor.GetAtomicNum() > 1 for neighbor in atom.GetNeighbors()) - 1
            for atom in (bond.GetBeginAtom(), bond.GetEndAtom())) >= 3 for bond in cc_bonds)
    flags['no_nonaromatic_CN_double'] = not cn_bonds
    flags['hetero_double_without_nonaromatic_CN'] = (
        not cn_bonds and any(flags[key] for key in ['carbonyl', 'thiocarbonyl', 'nitroso']))
    flags['nitrile_without_CC_triple'] = flags['nitrile'] and not flags['carbon_carbon_triple']
    flags['spiro'] = rdMolDescriptors.CalcNumSpiroAtoms(mol) > 0
    flags['bridgehead'] = rdMolDescriptors.CalcNumBridgeheadAtoms(mol) > 0
    branches = terminal_alkyl_branches(mol)
    radii = [terminal_alkyl_radius(mol, branch) for branch in branches]
    flags['long_terminal_alkyl'] = any(radius > screener.rules.max_alkyl_radius
                                      for radius in radii)
    matching = Chem.Mol(mol)
    Chem.Kekulize(matching)
    flags['ene_requires_aromatic_kekule'] = (not cn_bonds and not flags['carbon_carbon_triple']
                                                       and matching.HasSubstructMatch(screener.ene))
    site_reasons = [diene_site_reason(matching, path)
                    for path in matching.GetSubstructMatches(screener.diene)]
    flags['constrained_endocyclic_exocyclic_diene_site_present'] = any(
        reason == 'constrained_endocyclic_exocyclic_diene' for reason in site_reasons)
    flags['accepted_diene_site_present'] = 'accepted' in site_reasons
    flags['supported_ene_center_present'] = (matching.HasSubstructMatch(screener.ene)
                                              or matching.HasSubstructMatch(screener.alkyne))
    flags['supported_diene_center_present'] = matching.HasSubstructMatch(screener.diene)
    elements = Counter(atom.GetSymbol() for atom in mol.GetAtoms())
    charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    radicals = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    flags['within_declared_element_charge_radical_domain'] = (
        set(elements) <= screener.allowed and charge == 0 and radicals == 0)
    flags['unspecified_potential_stereo'] = any(str(info.specified) == 'Unspecified'
                                               for info in Chem.FindPotentialStereo(mol))
    decision = screener.evaluate(smiles)
    return {
        'smiles': smiles, 'heavy_atoms': mol.GetNumHeavyAtoms(),
        'molecular_weight': Descriptors.MolWt(mol), 'tpsa': rdMolDescriptors.CalcTPSA(mol),
        'logp': Descriptors.MolLogP(mol), 'fraction_csp3': rdMolDescriptors.CalcFractionCSP3(mol),
        'rings': rdMolDescriptors.CalcNumRings(mol),
        'rotatable_bonds': Lipinski.NumRotatableBonds(mol),
        'nonaromatic_CC_double_bonds': len(cc_bonds),
        'net_formal_charge': charge, 'radical_electrons': radicals,
        'fragments': len(Chem.GetMolFrags(mol)), 'elements': sorted(elements),
        'largest_terminal_alkyl': max((len(branch) for branch in branches), default=0),
        'largest_terminal_alkyl_radius': max(radii, default=0),
        'murcko_scaffold': MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False),
        'screening_ene_first_reason': decision.ene_reason, 'screening_diene_first_reason': decision.diene_reason,
        **flags,
    }


def assemble_molecules(pairs: list[dict], rows: dict, publications: set[str]) -> list[dict]:
    """One row per ordered role and molecule; do not count products as molecules."""
    groups = {}
    for pair in pairs:
        for role in ('ene', 'diene'):
            key = role, pair[f'{role}_smiles']
            item = groups.setdefault(key, {'role': role, 'smiles': key[1], 'pair_ids': set(),
                                          'record_ids': set(), 'papers': set(), 'source_types': set()})
            item['pair_ids'].add(pair['pair_id'])
            for record_id in pair['record_ids']:
                row = rows[record_id]
                if row['catalyst_only_eligibility'] != 'include_data':
                    raise ValueError('Excluded record entered substrate analysis')
                item['record_ids'].add(record_id)
                item['source_types'].add(row['source_category'])
                item['papers'].update({parent_identifier(value) for value in identifiers(row['sources'])}
                                      & publications)
    return [{**item, **{key: sorted(item[key]) for key in
                        ['pair_ids', 'record_ids', 'papers', 'source_types']}}
            for _, item in sorted(groups.items())]


def summarize_motifs(molecules: list[dict], flag_names: list[str]) -> list[dict]:
    result = []
    for role in ('ene', 'diene'):
        for source in ('All', 'Experimental', 'Computed'):
            subset = [row for row in molecules if row['role'] == role
                      and (source == 'All' or source in row['source_types'])]
            by_paper = defaultdict(list)
            for row in subset:
                for paper in row['papers']:
                    by_paper[paper].append(row)
            for name in flag_names:
                present = [row for row in subset if row[name]]
                result.append({
                    'role': role, 'source_type': source, 'feature': name,
                    'unique_molecules': len(present), 'denominator_molecules': len(subset),
                    'unique_molecule_percent': 100 * len(present) / len(subset) if subset else None,
                    'paper_balanced_percent': float(np.mean([
                        100 * sum(row[name] for row in members) / len(members)
                        for members in by_paper.values()])) if by_paper else None,
                    'papers_in_denominator': len(by_paper),
                    'papers_with_feature': len({paper for row in present for paper in row['papers']}),
                })
    return result


def build(release: Path, request: Path, output: Path) -> None:
    from tricycle_reactionopt import screening_rules

    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Output must be empty')
    config = tomllib.loads(request.read_text())
    screener = screening_rules.SubstrateScreener(screening_rules.ScreeningRules.from_mapping(config['rules']))
    with (release / 'reactions.csv').open(newline='') as stream:
        raw = list(csv.DictReader(stream))
    rows = {row['record_id']: row for row in raw}
    if len(rows) != len(raw):
        raise ValueError('Duplicate reaction observation IDs')
    papers = {row['identifier']: row for row in load(release / 'paper-contributions.json')
              if row['kind'] == 'publication'}
    pairs = load(release / 'figures/retained-pairs.json')
    molecules = assemble_molecules(pairs, rows, set(papers))
    features = {smiles: molecular_features(smiles, screener) for smiles in
                sorted({row['smiles'] for row in molecules})}
    molecules = [{**row, **features[row['smiles']],
                  'molecule_id': hashlib.sha256(json.dumps([row['role'], row['smiles']]).encode()).hexdigest(),
                  'observation_count': len(row['record_ids']), 'pair_count': len(row['pair_ids'])}
                 for row in molecules]
    output.mkdir(parents=True, exist_ok=True)
    flags = [key for key, value in next(iter(features.values())).items() if isinstance(value, bool)]
    motif_summary = summarize_motifs(molecules, flags)
    write_csv(output / 'substrates.csv', molecules, list(molecules[0]))
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=True)
    np.savez_compressed(
        output / 'historical-ecfp6.npz',
        ecfp6=np.stack([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(row['smiles']))
                        for row in molecules]),
        molecule_ids=np.array([row['molecule_id'] for row in molecules]),
        roles=np.array([row['role'] for row in molecules]),
        smiles=np.array([row['smiles'] for row in molecules]),
    )
    write_csv(output / 'motif-prevalence.csv', motif_summary, list(motif_summary[0]))
    source_coverage, rule_coverage, examples, descriptors, scaffolds = [], [], [], [], []
    motif_rule_coverage = []
    for role in ('ene', 'diene'):
        subset = [row for row in molecules if row['role'] == role]
        for source in ('All', 'Experimental', 'Computed'):
            members = [row for row in subset if source == 'All' or source in row['source_types']]
            for domain in ('All', 'Declared element/charge/radical domain'):
                selected = [row for row in members if domain == 'All'
                            or row['within_declared_element_charge_radical_domain']]
                counter = Counter(row[f'screening_{role}_first_reason'] for row in selected)
                rule_coverage.extend({'role': role, 'source_type': source, 'domain': domain,
                                      'first_reason': reason, 'unique_molecules': count,
                                      'denominator_molecules': len(selected)}
                                     for reason, count in sorted(counter.items()))
            for name in ['heavy_atoms', 'molecular_weight', 'tpsa', 'logp', 'fraction_csp3',
                         'rings', 'rotatable_bonds', 'largest_terminal_alkyl']:
                values = np.array([row[name] for row in members])
                if len(values):
                    descriptors.append({'role': role, 'source_type': source, 'descriptor': name,
                                        'n': len(values), **dict(zip(
                                            ['min', 'p10', 'p25', 'median', 'p75', 'p90', 'max'],
                                            map(float, np.quantile(values, [0, .1, .25, .5, .75, .9, 1])), strict=True))})
        for paper in papers:
            members = [row for row in subset if paper in row['papers']]
            if members:
                source_coverage.append({'role': role, 'paper': paper, 'title': papers[paper]['title'],
                                        'unique_molecules': len(members),
                                        'accepted_molecules': sum(row[f'screening_{role}_first_reason'] == 'accepted'
                                                                     for row in members)})
        for name in flags:
            matching = [row for row in subset if row[name]]
            motif_rule_coverage.extend({'role': role, 'feature': name, 'first_reason': reason,
                                        'unique_molecules': count, 'denominator_molecules': len(matching)}
                                       for reason, count in sorted(Counter(
                                           row[f'screening_{role}_first_reason'] for row in matching).items()))
            selected = sorted([row for row in subset if row[name]], key=lambda row: (
                'Experimental' not in row['source_types'], -len(row['papers']), row['heavy_atoms'], row['smiles']))[:5]
            examples.extend({'role': role, 'feature': name, 'smiles': row['smiles'],
                             'source_types': row['source_types'], 'papers': row['papers'],
                             'first_reason': row[f'screening_{role}_first_reason']} for row in selected)
        for scaffold, count in Counter(row['murcko_scaffold'] for row in subset).most_common():
            scaffolds.append({'role': role, 'murcko_scaffold': scaffold,
                              'unique_molecules': count, 'acyclic_empty_scaffold': not scaffold})
    for name, data in [('rule-coverage', rule_coverage), ('descriptor-distributions', descriptors),
                       ('paper-substrate-coverage', source_coverage), ('motif-examples', examples),
                       ('scaffolds', scaffolds), ('motif-rule-coverage', motif_rule_coverage)]:
        write_csv(output / f'{name}.csv', data, list(data[0]))
    # Counts are nonexclusive molecular motif co-occurrences, not assigned-site families.
    ene_tags = ['maleimide', 'maleic_anhydride', 'carbonyl_conjugated_CC', 'cyano_conjugated_CC',
                'styrenyl_CC', 'terminal_CC', 'cyclic_nonaromatic_CC', 'imine', 'carbon_carbon_triple']
    diene_tags = ['nonaromatic_carbon_diene', 'cyclopentadiene', 'furan', 'thiophene', 'pyrrole',
                  'tetrazine_1245', 'triazine_123', 'anthracene', 'nonaromatic_heterodiene']
    combinations = Counter()
    for pair in pairs:
        for source in ('All', *pair['source_types']):
            for ene in ene_tags:
                if features[pair['ene_smiles']][ene]:
                    for diene in diene_tags:
                        if features[pair['diene_smiles']][diene]:
                            combinations[source, ene, diene] += 1
    data = [{'source_type': source, 'ene_motif': ene, 'diene_motif': diene,
             'observed_ordered_pairs': combinations[source, ene, diene]}
            for source in ('All', 'Experimental', 'Computed') for ene in ene_tags for diene in diene_tags]
    write_csv(output / 'motif-pair-coverage.csv', data, list(data[0]))
    pair_pass = {}
    for source in ('All', 'Experimental', 'Computed'):
        selected = [pair for pair in pairs if source == 'All' or source in pair['source_types']]
        domain = [pair for pair in selected if all(
            features[pair[f'{role}_smiles']]['within_declared_element_charge_radical_domain']
            for role in ('ene', 'diene'))]
        center_domain = [pair for pair in domain if all(
            features[pair[f'{role}_smiles']][f'supported_{role}_center_present']
            for role in ('ene', 'diene'))]
        pair_pass[source] = {
            'pairs': len(selected),
            'pairs_in_declared_element_charge_radical_domain': len(domain),
            'pairs_in_declared_domain_with_supported_center_queries': len(center_domain),
            'both_roles_pass_rules': sum(
                features[pair['ene_smiles']]['screening_ene_first_reason'] == 'accepted'
                and features[pair['diene_smiles']]['screening_diene_first_reason'] == 'accepted' for pair in selected),
        }
    stats = {
        'source_scope': 'Retained structurally recoverable intermolecular pairs; source roles unchanged',
        'observation_rows': len(rows), 'projected_observations': sum(pair['observation_count'] for pair in pairs),
        'pairs': len(pairs), 'unique_molecules_by_role': dict(Counter(row['role'] for row in molecules)),
        'strict_zinc_rule_replay': pair_pass, 'motif_flags_nonexclusive': True,
        'strict_zinc_rule_replay_is_not_historical_overlap': True,
        'motif_presence_is_not_reacting_site_assignment': True,
        'paper_balanced_prevalence': 'Mean of per-publication unique-molecule prevalence, separately by role and source; papers reusing a dataset are not independent studies',
        'scaffold_warning': 'Empty Murcko scaffolds represent diverse acyclic molecules, not a common reactive core',
        'rules_changed': False, 'nas_scanned': False, 'rdkit_version': rdBase.rdkitVersion,
        'fingerprint_reference': {'family': 'Morgan ECFP6', 'radius': 3, 'bits': 2048,
                                  'include_chirality': True, 'unit': 'One molecule in one source role',
                                  'file': 'historical-ecfp6.npz'},
        'screening_rules': screener.rules.to_dict(),
        'motif_smarts': MOTIFS,
        'source_bindings': [{'path': str(path.resolve()), 'sha256': sha256(path)} for path in
                            [release / 'reactions.csv', release / 'figures/retained-pairs.json',
                             release / 'paper-contributions.json', request, Path(screening_rules.__file__), Path(__file__)]],
    }
    dump(output / 'structure-audit.json', stats)
    print(json.dumps({key: stats[key] for key in
                      ['unique_molecules_by_role', 'strict_zinc_rule_replay', 'rules_changed', 'nas_scanned']}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.release, args.request, args.out)


if __name__ == '__main__':
    main()
