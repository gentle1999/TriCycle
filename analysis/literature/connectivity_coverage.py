"""Separate historical connectivity coverage from strict ZINC stereo eligibility."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .projections import dump, load, sha256, write_csv


@cache
def connectivity_key(smiles: str) -> str:
    """Remove maps and stereo, retaining isotopes, charges, fragments and bonds."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid source molecular graph')
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def stock_overlap(pairs: list[dict], ene: list[str] | None, diene: list[str] | None) -> dict:
    """Exact connectivity availability; never infer stock data from a rule replay."""
    if ene is None or diene is None:
        return {'stock_measured': False, 'historical_ene_overlap': None,
                'historical_diene_overlap': None, 'historical_pair_availability': None}
    e, d = {connectivity_key(s) for s in ene}, {connectivity_key(s) for s in diene}
    keys = {(connectivity_key(p['ene_smiles']), connectivity_key(p['diene_smiles'])) for p in pairs}
    return {'stock_measured': True, 'historical_ene_overlap': len({x for x, _ in keys} & e),
            'historical_diene_overlap': len({y for _, y in keys} & d),
            'historical_pair_availability': sum(x in e and y in d for x, y in keys)}


def build(release: Path, request: Path, output: Path) -> None:
    import tomllib

    from tricycle_reactionopt import screening_rules

    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Output must be empty')
    rules = screening_rules.ScreeningRules.from_mapping(tomllib.loads(request.read_text())['rules'])
    screener = screening_rules.SubstrateScreener(rules)
    pairs = load(release / 'figures/retained-pairs.json')
    with (release / 'reactions.csv').open(newline='') as stream:
        records = {r['record_id']: r for r in csv.DictReader(stream)}
    molecules, grouped_pairs, decisions = {}, {}, {}
    for pair in pairs:
        key = tuple(connectivity_key(pair[f'{role}_smiles']) for role in ('ene', 'diene'))
        p = grouped_pairs.setdefault(key, {'ene_connectivity': key[0], 'diene_connectivity': key[1],
                                           'original_pair_ids': set(), 'record_ids': set(), 'source_types': set(),
                                           'nonstereo_policy_compatible': False})
        p['original_pair_ids'].add(pair['pair_id'])
        p['record_ids'].update(pair['record_ids'])
        p['source_types'].update(pair['source_types'])
        for role, smiles in zip(('ene', 'diene'), key, strict=True):
            m = molecules.setdefault((role, smiles), {
                'role': role, 'connectivity_smiles': smiles, 'source_stereo_smiles': set(),
                'record_ids': set(), 'source_types': set(), 'sources': set(),
            })
            m['source_stereo_smiles'].add(pair[f'{role}_smiles'])
            m['record_ids'].update(pair['record_ids'])
            for record_id in pair['record_ids']:
                r = records[record_id]
                m['source_types'].add(r['source_category'])
                m['sources'].update(r['sources'].splitlines())
        reasons = []
        for role in ('ene', 'diene'):
            source_smiles = pair[f'{role}_smiles']
            decision_key = role, source_smiles
            if decision_key not in decisions:
                decision = screener.evaluate_historical_connectivity(source_smiles)
                decisions[decision_key] = getattr(decision, f'{role}_reason')
            reasons.append(decisions[decision_key])
        p['nonstereo_policy_compatible'] |= all(reason == 'accepted' for reason in reasons)
    mol_rows = []
    for _key, m in sorted(molecules.items()):
        by_variant = {s: decisions[m['role'], s] for s in sorted(m['source_stereo_smiles'])}
        reasons = set(by_variant.values())
        reason = ('accepted' if 'accepted' in reasons else next(iter(reasons))
                  if len(reasons) == 1 else 'source_representation_dependent')
        m['nonstereo_policy_reason'] = reason
        m['nonstereo_diagnostics_by_source_variant'] = by_variant
        m['nonstereo_diagnostic_varies_by_source_representation'] = len(reasons) > 1
        m['source_stereo_variant_count'] = len(m['source_stereo_smiles'])
        mol_rows.append({**m, **{k: sorted(v) for k, v in m.items() if isinstance(v, set)}})
    pair_rows = []
    for _key, p in sorted(grouped_pairs.items()):
        pair_rows.append({**p, **{k: sorted(v) for k, v in p.items() if isinstance(v, set)}})
    result = []
    for source in ('All', 'Experimental', 'Computed'):
        selected = [p for p in pair_rows if source == 'All' or source in p['source_types']]
        result.append({'source_type': source, 'historical_connectivity_pairs': len(selected),
                       'nonstereo_policy_compatible_pairs': sum(p['nonstereo_policy_compatible'] for p in selected)})
    output.mkdir(parents=True, exist_ok=True)
    # write_csv serializes lists; serialize the per-variant map explicitly as JSON.
    for m in mol_rows:
        m['nonstereo_diagnostics_by_source_variant'] = json.dumps(m['nonstereo_diagnostics_by_source_variant'])
    write_csv(output / 'historical-connectivity-substrates.csv', mol_rows, list(mol_rows[0]))
    write_csv(output / 'historical-connectivity-pairs.csv', pair_rows, list(pair_rows[0]))
    excluded = [m for m in mol_rows if m['nonstereo_policy_reason'] != 'accepted']
    write_csv(output / 'historical-nonstereo-policy-exclusions.csv', excluded, list(mol_rows[0]))
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False)
    np.savez_compressed(output / 'historical-connectivity-ecfp6.npz',
                        ecfp6=np.stack([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(m['connectivity_smiles']))
                                        for m in mol_rows]),
                        roles=np.array([m['role'] for m in mol_rows]),
                        smiles=np.array([m['connectivity_smiles'] for m in mol_rows]))
    stats = {
        'historical_connectivity_molecules': dict(Counter(m['role'] for m in mol_rows)),
        'nonstereo_policy_reasons_by_role': {
            role: dict(Counter(m['nonstereo_policy_reason'] for m in mol_rows if m['role'] == role))
            for role in ('ene', 'diene')},
        'pair_summary': result, 'actual_stock_overlap': stock_overlap(pairs, None, None),
        'fingerprint': {'radius': 3, 'bits': 2048, 'include_chirality': False},
        'primary_identity': 'Ordered molecular connectivity with stereo removed; isotopes, formal charges, fragments and bond orders retained',
        'r08_applies_to_zinc_only': True, 'existing_chiral_projections_unchanged': True,
        'policy_compatibility_is_not_stock_overlap': True,
        'screening_rules': rules.to_dict(),
        'diagnostic_policy': 'Evaluate source graph representations with R08 skipped; a group is compatible when a source variant passes. Preserve any representation-dependent ring-query outcomes rather than changing runtime Kekule semantics.',
        'source_bindings': [{'path': str(p.resolve()), 'sha256': sha256(p)} for p in
                            [release / 'reactions.csv', release / 'figures/retained-pairs.json', request,
                             Path(screening_rules.__file__), Path(__file__)]],
    }
    dump(output / 'audit.json', stats)
    print({k: v for k, v in stats.items() if k not in ['source_bindings', 'primary_identity']})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.release, args.request, args.out)


if __name__ == '__main__':
    main()
