"""Completed substrate promotion cannot weaken a class diversity floor."""

import csv
import json
import sqlite3

from rdkit import rdBase
from tricycle_reactionopt.screening import _sha256
from tricycle_reactionopt.success_preserving_selection import (
    SuccessPreservingRequest,
    promote_successes,
)


def _write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_only_non_decreasing_class_distance_promotes_successes(tmp_path):
    baseline, candidates, result = (tmp_path / name for name in ('baseline', 'candidates', 'result'))
    baseline.mkdir()
    candidates.mkdir()
    def row(role, smiles, bits, rank, mode='maxmin'):
        return {'role': role, 'isomeric_smiles': smiles, 'ecfp6_on_bits': json.dumps(bits),
                'class_id': role + '-class', 'class_available': '4', 'class_quota': '2',
                'class_seed': '42', 'pick_rank': str(rank), 'selection_mode': mode}
    for role in ('ene', 'diene'):
        _write(baseline / f'selected-{role}.csv', [row(role, 'A', [0], 1), row(role, 'B', [1], 2)])
        _write(candidates / f'selected-{role}.csv', [row(role, 'A', [0], 1),
            row(role, 'B', [1], 2), row(role, 'C', [0, 1], 3), row(role, 'D', [2], 4)])
    for directory in (baseline, candidates):
        (directory / 'selection.json').write_text(json.dumps({
            'status': 'succeeded', 'fingerprint': {'bits': 8},
            'classification_version': 'test', 'screening_rules': {},
            'roles': {role: {'selected_sha256': _sha256(directory / f'selected-{role}.csv')}
                      for role in ('ene', 'diene')}}))
    success = tmp_path / 'success.csv'
    _write(success, [{'role': 'ene', 'isomeric_smiles': 'C'},
                     {'role': 'ene', 'isomeric_smiles': 'D'},
                     {'role': 'diene', 'isomeric_smiles': 'C'}])
    report = promote_successes(SuccessPreservingRequest(
        str(baseline), str(candidates), str(success), _sha256(success), str(result)))
    ene = list(csv.DictReader((result / 'selected-ene.csv').open()))
    diene = list(csv.DictReader((result / 'selected-diene.csv').open()))
    assert {row['isomeric_smiles'] for row in ene} == {'C', 'D'}
    assert {row['isomeric_smiles'] for row in diene} == {'A', 'B'}
    assert report['roles']['ene']['successful_final'] == 2
    assert report['roles']['diene']['successful_final'] == 0


def test_classified_pool_candidates_preserve_stock_provenance(tmp_path):
    baseline = tmp_path / 'baseline'
    classification = tmp_path / 'classification'
    result = tmp_path / 'result'
    baseline.mkdir()
    classification.mkdir()
    for role in ('ene', 'diene'):
        _write(baseline / f'selected-{role}.csv', [{
            'role': role, 'isomeric_smiles': 'C=C' if role == 'ene' else 'C=CC=C',
            'ecfp6_on_bits': '[0]', 'class_id': role + '-class',
            'class_available': '2', 'class_quota': '1', 'class_seed': '42',
            'pick_rank': '1', 'selection_mode': 'maxmin'}])
    database = classification / 'classified-substrates.sqlite'
    with sqlite3.connect(database) as connection:
        connection.execute('CREATE TABLE molecules (role TEXT, isomeric_smiles TEXT, '
                           'connectivity_smiles TEXT, canonical_smiles TEXT, structure_id TEXT, '
                           'zinc_id TEXT, source_file TEXT, source_line INTEGER, source_rows INTEGER, '
                           'class_id TEXT, features_json TEXT, heavy_atom_count INTEGER)')
        connection.execute('INSERT INTO molecules VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                           ('ene', 'CC=C', 'CC=C', 'CC=C', 'stock-id', '123',
                            'stock.smi', 7, 1, 'ene-class', '{}', 3))
    (classification / 'classification.json').write_text(json.dumps({
        'status': 'succeeded', 'version': 'test', 'screening_rules': {},
        'rdkit_version': rdBase.rdkitVersion}))
    (baseline / 'selection.json').write_text(json.dumps({
        'status': 'succeeded', 'fingerprint': {'bits': 2048, 'includeChirality': True},
        'classification_version': 'test', 'screening_rules': {},
        'request': {'excluded_substrates_csv': None},
        'source_bindings': {str(path): _sha256(path) for path in (
            classification / 'classification.json', database)},
        'roles': {role: {'selected_sha256': _sha256(baseline / f'selected-{role}.csv')}
                  for role in ('ene', 'diene')}}))
    success = tmp_path / 'success.csv'
    _write(success, [{'role': 'ene', 'isomeric_smiles': 'CC=C'}])
    report = promote_successes(SuccessPreservingRequest(
        str(baseline), str(classification), str(success), _sha256(success), str(result)))
    selected = list(csv.DictReader((result / 'selected-ene.csv').open()))
    assert report['candidate_kind'] == 'classified_pool'
    assert selected[0]['isomeric_smiles'] == 'CC=C'
    assert selected[0]['zinc_id'] == '123'
    assert selected[0]['source_file'] == 'stock.smi'
    assert selected[0]['selection_mode'] == 'success_swap'
