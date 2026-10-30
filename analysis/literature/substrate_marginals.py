"""Compare independent chemical dimensions against complete screened role pools."""

from __future__ import annotations

import argparse
import json
import sqlite3
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

from .molecular_projection import digest, read_csv, verify_sources
from .projections import dump, load, write_csv

GROUPS = ('screened', 'selected', 'history')
DIMENSIONS = ('center_type', 'substitution_total', 'extra_substitution_total',
              'ring_bonds', 'aromatic_core', 'local_functional_tags')
FUNCTIONAL = ('carbonyl', 'nitrile', 'nitro', 'sulfonyl', 'oxygen_attached',
              'nitrogen_attached', 'sulfur_attached', 'halogen_attached', 'aromatic_attached')
UNASSIGNED = 'Unassigned'


def marginal_values(features: dict) -> dict[str, list[str]]:
    """Project each recorded dimension separately; no Cartesian class labels."""
    return {
        'center_type': [features['center_type']],
        'substitution_total': [str(features['substitution_total'])],
        'extra_substitution_total': [str(features['extra_substitution_total'])],
        'ring_bonds': [str(features['oriented_ring_bonds'].count('1'))],
        'aromatic_core': ['Yes' if features['aromatic_core'] else 'No'],
        'local_functional_tags': sorted(set(features['local_functional_tags']) & set(FUNCTIONAL)),
    }


def add_features(counts: dict, features: dict | None, weight: int = 1) -> None:
    values = marginal_values(features) if features is not None else {d: [UNASSIGNED] for d in DIMENSIONS}
    for dimension, categories in values.items():
        counts[dimension].update({category: weight for category in categories})


def comparison_rows(counts: dict, totals: dict) -> list[dict]:
    rows = []
    for role in ('ene', 'diene'):
        for dimension in DIMENSIONS:
            categories = set().union(*(counts[role][g][dimension] for g in GROUPS))
            if dimension == 'local_functional_tags':
                categories.update(FUNCTIONAL)
            for category in sorted(categories):
                baseline = counts[role]['screened'][dimension][category] / totals[role]['screened']
                for group in GROUPS:
                    n = counts[role][group][dimension][category]
                    fraction = n / totals[role][group]
                    rows.append({'role': role, 'dimension': dimension, 'category': category, 'group': group,
                                 'molecules': n, 'role_molecules': totals[role][group], 'fraction': fraction,
                                 'screened_fraction': baseline, 'difference_pp': 100 * (fraction - baseline),
                                 'fold_vs_screened': fraction / baseline if baseline else None,
                                 'baseline_zero': baseline == 0,
                                 'exclusive_dimension': dimension != 'local_functional_tags'})
    return rows


def prepare(request: Path) -> Path:
    from rdkit import Chem, rdBase
    from tricycle_reactionopt import screening_rules, substrate_classes
    from tricycle_reactionopt.screening_rules import ScreeningRules, SubstrateScreener
    from tricycle_reactionopt.substrate_classes import SubstrateClassifier

    config = tomllib.loads(request.read_text())
    source, output = Path(config['molecular_dir']), Path(config['output_dir'])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a fresh output directory')
    original = load(source / 'request.json')
    bindings = verify_sources(original)
    selected, classified = Path(original['selection_dir']), Path(original['classification_dir'])
    frozen, population = load(selected / 'selection.json'), load(classified / 'classification.json')
    if frozen['rdkit_version'] != rdBase.rdkitVersion:
        raise ValueError('RDKit differs from the frozen classifier environment')
    for module in (screening_rules, substrate_classes):
        assert module.__file__ is not None
        path = Path(module.__file__)
        if digest(path) != frozen['code_bindings'][str(path)]:
            raise ValueError(f'Classification code differs from frozen selection: {path}')
        bindings.append({'path': str(path.resolve()), 'sha256': digest(path)})
    rules = ScreeningRules.from_mapping(frozen['screening_rules'])
    classifier = SubstrateClassifier(rules)
    screener = SubstrateScreener(rules)
    output.mkdir(parents=True, exist_ok=True)
    dump(output / 'request.json', config)
    dump(output / 'screening-rules.json', frozen['screening_rules'])
    counts: dict[str, dict[str, dict[str, Counter[str]]]] = {role: {g: {d: Counter() for d in DIMENSIONS} for g in GROUPS} for role in ('ene', 'diene')}
    totals: dict[str, Counter[str]] = {role: Counter() for role in ('ene', 'diene')}
    selected_lookup = {role: {r['isomeric_smiles']: r['class_id'] for r in read_csv(selected / f'selected-{role}.csv')}
                       for role in ('ene', 'diene')}
    selected_records = []
    database = classified / 'classified-substrates.sqlite'
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as conn:
        for role in ('ene', 'diene'):
            print(f'Aggregating all {role} molecules in the P95 pool', flush=True)
            for smiles, raw in conn.execute('SELECT isomeric_smiles,features_json FROM molecules WHERE role=?', (role,)):
                features = json.loads(raw)
                add_features(counts[role]['screened'], features)
                totals[role]['screened'] += 1
                if smiles in selected_lookup[role]:
                    if features['class_id'] != selected_lookup[role][smiles]:
                        raise ValueError('Selected class disagrees with pool features')
                    add_features(counts[role]['selected'], features)
                    totals[role]['selected'] += 1
                    selected_records.append({'role': role, 'smiles': smiles, 'features': features})
            if totals[role]['screened'] != population['roles'][role]['classified_stereoisomers']:
                raise ValueError('Pool count mismatch')
            if totals[role]['selected'] != len(selected_lookup[role]):
                raise ValueError('Selected molecule missing from pool')
            print(f'{role}: {totals[role]["screened"]:,} pool, {totals[role]["selected"]:,} selected', flush=True)
    dump(output / 'selected-features.json', selected_records)
    history = load(Path(original['history_dir']) / 'figures/retained-pairs.json')
    records: list[dict[str, Any]] = []
    statuses: dict[str, Counter[str]] = {role: Counter() for role in ('ene', 'diene')}
    for role in ('ene', 'diene'):
        smiles_set = sorted({p[f'{role}_smiles'] for p in history})
        for smiles in smiles_set:
            features, error = None, ''
            with rdBase.BlockLogs():
                try:
                    features = classifier.classify(smiles, role).to_dict()
                    status = 'classified'
                except ValueError as exc:
                    error = str(exc)
                    sites = screener.reactive_sites(Chem.MolFromSmiles(smiles))
                    requested = sites.ene_site_count if role == 'ene' else sites.diene_site_count
                    if requested == 0:
                        status = 'no_supported_site_in_requested_role'
                    elif requested > 1:
                        status = 'multiple_inequivalent_sites_in_requested_role'
                    elif sites.ene_site_count and sites.diene_site_count:
                        status = 'both_roles_present'
                    else:
                        status = 'outside_declared_class_catalog'
            add_features(counts[role]['history'], features)
            totals[role]['history'] += 1
            statuses[role][status] += 1
            records.append({'role': role, 'smiles': smiles, 'status': status, 'error': error, 'features': features})
        print(f'Historical {role}: {dict(statuses[role])}', flush=True)
    dump(output / 'historical-features.json', records)
    rows = comparison_rows(counts, totals)
    write_csv(output / 'dimension-comparison.csv', rows, list(rows[0]))
    checks = {}
    for role in totals:
        for group in GROUPS:
            for dimension in DIMENSIONS:
                values = counts[role][group][dimension]
                valid = (sum(values.values()) == totals[role][group] if dimension != 'local_functional_tags'
                         else all(v <= totals[role][group] for v in values.values()))
                checks[f'{role}/{group}/{dimension}'] = valid
    if not all(checks.values()):
        raise ValueError('Category denominator conservation failed')
    dump(output / 'validation.json', checks)
    dump(output / 'preparation.json', {
        'totals': totals, 'historical_classification_status': statuses, 'source_bindings': bindings,
        'baseline': 'Complete P95-screened stereoisomer pool, separately by role; no sampling',
        'weighting': 'One vote per distinct role-specific isomeric molecule; no historical pair-frequency weighting',
        'cartesian_equivalence': 'Uniform full ene x diene combinations have the same marginal frequencies as each role pool',
        'history_policy': 'Keep all molecules in denominators; reuse the frozen unique-site classifier, with explicit Unassigned bins',
        'site_semantics': 'A supported unique site is a structural annotation, not proof of the historical reacting center',
        'dimensions': list(DIMENSIONS), 'functional_tags': list(FUNCTIONAL),
        'request_binding': {'path': str(request.resolve()), 'sha256': digest(request)},
        'code_sha256': digest(Path(__file__)),
        'files': {name: digest(output / name) for name in ('dimension-comparison.csv', 'historical-features.json',
                                                         'selected-features.json', 'request.json')},
    })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'render'))
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.path)
    else:
        from .substrate_marginals_report import render
        render(args.path)


if __name__ == '__main__':
    main()
