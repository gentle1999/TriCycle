"""Quota conservation and stereoisomer/provenance integrity for class-local MaxMin."""

import csv
import json
import sqlite3
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from tricycle_reactionopt import screening_rules, substrate_classes
from tricycle_reactionopt.screening import _sha256
from tricycle_reactionopt.screening_rules import ScreeningRules
from tricycle_reactionopt.stratified_substrate_selection import (
    StratifiedSelectionRequest,
    allocate_quotas,
    maxmin_indices,
    select,
)
from tricycle_reactionopt.substrate_classes import CLASS_VERSION, SubstrateClassifier
from tricycle_reactionopt.substrate_selection import connectivity, stereoisomer_identity
from tricycle_reactionopt.substrate_sizes import SizeTruncationRequest, quantile, truncate


def test_quota_rounding_capacity_and_input_order():
    assert allocate_quotas({'c': 10, 'a': 10, 'b': 10}, 5, 1) == {'a': 2, 'b': 2, 'c': 1}
    assert allocate_quotas({'small': 1, 'large': 100, 'empty': 0}, 100, 0) == {
        'empty': 0, 'large': 99, 'small': 1}
    assert allocate_quotas({'a': 1, 'b': 3, 'c': 100}, 10, 2) == {'a': 1, 'b': 2, 'c': 7}
    with pytest.raises(ValueError, match='minimums'):
        allocate_quotas({'a': 10, 'b': 10}, 3, 2)
    with pytest.raises(ValueError, match='inventory'):
        allocate_quotas({'a': 2}, 3, 1)


def test_maxmin_greedy_distance_and_identical_fingerprints():
    fps = [DataStructs.ExplicitBitVect(16) for _ in range(6)]
    for fp, bits in zip(fps, [(0,), (0, 1), (2,), (2, 3), (4,), (0, 4)], strict=True):
        for bit in bits:
            fp.SetBit(bit)
    chosen = maxmin_indices(fps, 4, 42)
    assert chosen == maxmin_indices(fps, 4, 42)
    for rank, index in enumerate(chosen[1:], 1):
        prior = chosen[:rank]
        distances = {j: 1-max(DataStructs.TanimotoSimilarity(fps[j], fps[k]) for k in prior)
                     for j in range(len(fps)) if j not in prior}
        assert distances[index] == max(distances.values())
    identical = [DataStructs.ExplicitBitVect(16) for _ in range(8)]
    assert len(set(maxmin_indices(identical, 6, 42))) == 6


def _classification(path):
    path.mkdir()
    classifier = SubstrateClassifier(ScreeningRules())
    db = path / 'classified-substrates.sqlite'
    conn = sqlite3.connect(db)
    conn.execute('CREATE TABLE molecules(role, isomeric_smiles, connectivity_smiles, canonical_smiles, '
                 'structure_id, zinc_id, source_file, source_line, source_rows, class_id, features_json, '
                 'PRIMARY KEY(role,isomeric_smiles))')
    molecules = {'ene': ['C=C[C@H](F)Cl', 'C=C[C@@H](F)Cl', 'C=C', 'C#C', 'C=CF'],
                 'diene': ['C=CC=C', 'C1C=CC=C1']}
    counts = Counter()
    rows = []
    for role, smiles in molecules.items():
        for value in smiles:
            identity = stereoisomer_identity(value)
            features = classifier.classify(identity, role).to_dict()
            counts[features['class_id']] += 1
            rows.append((role, identity, connectivity(identity), identity, f'struct-{len(rows)}',
                         f'ZINC{len(rows):08}', 'stock.smi', len(rows)+2, 1,
                         features['class_id'], json.dumps(features)))
    conn.executemany('INSERT INTO molecules VALUES (?,?,?,?,?,?,?,?,?,?,?)', rows)
    conn.commit()
    conn.close()
    catalog = substrate_classes.class_catalog()
    for row in catalog:
        row['stereoisomers'] = counts[row['class_id']]
    with (path / 'class-counts.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalog[0]))
        writer.writeheader()
        writer.writerows(catalog)
    metadata = {'status': 'succeeded', 'version': CLASS_VERSION, 'conservation_verified': True,
        'source_pools_unchanged': True, 'rdkit_version': rdBase.rdkitVersion,
        'code_bindings': {str(Path(m.__file__)): _sha256(Path(m.__file__))
                          for m in (screening_rules, substrate_classes)},
        'screening_rules': ScreeningRules().to_dict(), 'theoretical_classes': len(catalog),
        'roles': {role: {'classified_stereoisomers': len(values)} for role, values in molecules.items()},
        'outputs': {name: {'sha256': _sha256(path / name)}
                    for name in ('classified-substrates.sqlite', 'class-counts.csv')}}
    (path / 'classification.json').write_text(json.dumps(metadata))


def test_complete_selection_retains_stereo_provenance_and_parallel_determinism(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    request = StratifiedSelectionRequest(str(source), str(tmp_path / 'one'), ene_count=5,
        diene_count=2, minimum_per_class=1, workers=1)
    result = select(request)
    parallel = replace(request, output_dir=str(tmp_path / 'two'), workers=2)
    second = select(parallel)
    assert result['status'] == second['status'] == 'succeeded'
    assert result['historical_prior_used'] is False
    assert result['selected_revalidated'] and result['source_unchanged']
    assert result['role_connectivity_sets_disjoint']
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=True)
    for role, n in [('ene', 5), ('diene', 2)]:
        p = Path(request.output_dir) / f'selected-{role}.csv'
        assert p.read_bytes() == (Path(parallel.output_dir) / p.name).read_bytes()
        with p.open(newline='') as stream:
            selected = list(csv.DictReader(stream))
        assert len(selected) == len({r['isomeric_smiles'] for r in selected}) == n
        assert all(r['zinc_id'].startswith('ZINC') and r['source_file']=='stock.smi' for r in selected)
        assert all('structure_id' not in r and 'features_json' not in r
                   and next(iter(r)) == 'zinc_id' for r in selected)
        for row in selected:
            fp = generator.GetFingerprint(Chem.MolFromSmiles(row['isomeric_smiles']))
            assert list(fp.GetOnBits()) == json.loads(row['ecfp6_on_bits'])
        if role == 'ene':
            pair = [r for r in selected if '@' in r['isomeric_smiles']]
            assert len(pair) == 2 and pair[0]['connectivity_smiles'] == pair[1]['connectivity_smiles']
    with pytest.raises(FileExistsError):
        select(request)


def test_tampered_classification_rejected_before_output(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    with (source / 'class-counts.csv').open('a') as stream:
        stream.write('\n')
    output = tmp_path / 'selected'
    with pytest.raises(ValueError, match='changed'):
        select(StratifiedSelectionRequest(str(source), str(output), ene_count=5, diene_count=2,
                                          minimum_per_class=1))
    assert not output.exists()


def test_partial_class_selection_honors_quotas(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    output = tmp_path / 'selected'
    result = select(StratifiedSelectionRequest(str(source), str(output), ene_count=4,
        diene_count=2, minimum_per_class=1, workers=1))
    with (output / 'selected-ene.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert result['roles']['ene']['selected'] == 4
    assert any(r['selection_mode'] == 'maxmin' for r in rows)
    counts = Counter(r['class_id'] for r in rows)
    assert all(counts[r['class_id']] == int(r['class_quota']) for r in rows)


def test_checksum_bound_exclusion_precedes_quota_and_maxmin(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    identity = stereoisomer_identity('C=CF')
    excluded = tmp_path / 'excluded.csv'
    excluded.write_text('role,isomeric_smiles,reason\nene,' + identity + ',failed_original_protocol\n')
    request = StratifiedSelectionRequest(str(source), str(tmp_path / 'selected'),
        ene_count=4, diene_count=2, minimum_per_class=0, workers=1,
        excluded_substrates_csv=str(excluded), excluded_substrates_sha256=_sha256(excluded))
    result = select(request)
    rows = list(csv.DictReader((tmp_path / 'selected' / 'selected-ene.csv').open()))
    assert len(rows) == 4 and identity not in {row['isomeric_smiles'] for row in rows}
    assert result['excluded_substrates']['counts']['ene'] == 1
    with pytest.raises(ValueError, match='checksum'):
        select(replace(request, output_dir=str(tmp_path / 'bad'), excluded_substrates_sha256='0'*64))


def test_request_rejects_historical_priors():
    with pytest.raises(TypeError):
        StratifiedSelectionRequest('source', 'out', historical_prior='history')


def test_heavy_atom_quantile_keeps_integer_boundary_ties():
    assert quantile({2: 1, 3: 8, 7: 1}, .9) == 3
    assert quantile({2: 1, 3: 8, 7: 1}, .95) == 7


def test_size_truncation_precedes_recounting_and_sampling(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    output = tmp_path / 'trimmed'
    result = truncate(SizeTruncationRequest(str(source), str(output),
                                            ene_max_heavy_atoms=3, diene_max_heavy_atoms=4, workers=1))
    assert result['status'] == 'succeeded' and result['conservation_verified']
    assert result['roles']['ene']['classified_stereoisomers'] == 3
    assert result['roles']['diene']['classified_stereoisomers'] == 1
    assert result['roles']['ene']['removed_by_size_filter'] == 2
    assert result['roles']['diene']['removed_by_size_filter'] == 1
    assert result['roles']['ene']['maximum_heavy_atom_count'] == 3
    assert result['roles']['diene']['maximum_heavy_atom_count'] == 4
    sampled = tmp_path / 'sampled'
    chosen = select(StratifiedSelectionRequest(str(output), str(sampled),
                                               ene_count=3, diene_count=1, minimum_per_class=1, workers=1))
    assert chosen['status'] == 'succeeded'
    for role, cap in [('ene', 3), ('diene', 4)]:
        with (sampled/f'selected-{role}.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert all(int(row['heavy_atom_count']) <= cap for row in rows)
        assert all('structure_id' not in row and 'features_json' not in row for row in rows)


def test_percentile_caps_are_recomputed_per_full_role_and_retain_ties(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    # Ene sizes 2,2,3,5,5; diene sizes 4,5. Each role has its own denominator.
    median = truncate(SizeTruncationRequest(str(source), str(tmp_path/'median'),
                                            workers=1, quantile_probability=.5))
    assert median['post_screening_size_filter']['ene_max_heavy_atoms'] == 3
    assert median['post_screening_size_filter']['diene_max_heavy_atoms'] == 4
    assert median['roles']['ene']['classified_stereoisomers'] == 3
    assert median['roles']['diene']['classified_stereoisomers'] == 1
    high = truncate(SizeTruncationRequest(str(source), str(tmp_path/'high'),
                                          workers=1, quantile_probability=.8))
    # The two ene stereoisomers at size 5 both survive the rank-four boundary.
    assert high['post_screening_size_filter']['ene_max_heavy_atoms'] == 5
    assert high['roles']['ene']['classified_stereoisomers'] == 5
    assert high['roles']['diene']['classified_stereoisomers'] == 2
    assert sum(high['full_inventory_heavy_atom_histograms']['ene'].values()) == 5
    with pytest.raises(ValueError, match='pre-truncation'):
        truncate(SizeTruncationRequest(str(tmp_path/'median'), str(tmp_path/'again'),
                                      workers=1, quantile_probability=.95))


@pytest.mark.parametrize('fields', [
    {}, {'ene_max_heavy_atoms': 3}, {'quantile_probability': True},
    {'quantile_probability': 0}, {'quantile_probability': float('nan')},
    {'quantile_probability': float('inf')},
    {'quantile_probability': .95, 'ene_max_heavy_atoms': 38, 'diene_max_heavy_atoms': 34},
])
def test_size_request_rejects_ambiguous_or_invalid_cutoffs(fields):
    with pytest.raises(ValueError):
        SizeTruncationRequest('full', 'new', **fields)


def _fixed_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['role', 'substrate_id', 'smiles', 'screening_reason'])
        writer.writeheader()
        for role, identifier, smiles, reason in rows:
            writer.writerow(dict(role=role, substrate_id=identifier, smiles=smiles, screening_reason=reason))
    return str(path), _sha256(path)


def test_fixed_budget_excludes_duplicates_and_preserves_external_provenance(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    csv_path, digest = _fixed_csv(tmp_path / 'fixed.csv', [
        ('ene', 'initial-ethylene', 'C=C', 'accepted'),
        ('ene', 'external-imine', 'C=N', 'accepted'),
        ('diene', 'initial-butadiene', 'C=CC=C', 'accepted'),
    ])
    request = StratifiedSelectionRequest(str(source), str(tmp_path / 'selected'),
        ene_count=5, diene_count=2, minimum_per_class=0, workers=1,
        fixed_substrates_csv=csv_path, fixed_substrates_sha256=digest)
    result = select(request)
    second = select(replace(request, output_dir=str(tmp_path / 'parallel'), workers=2))
    assert result['historical_prior_used'] is True
    assert result['roles']['ene']['fixed_selected'] == 2
    assert result['roles']['ene']['sampled_selected'] == 3
    assert result['roles']['diene']['sampled_selected'] == 1
    assert second['status'] == 'succeeded'
    for role in ('ene', 'diene'):
        path = Path(request.output_dir) / f'selected-{role}.csv'
        assert path.read_bytes() == (tmp_path / 'parallel' / path.name).read_bytes()
        rows = list(csv.DictReader(path.open()))
        assert len({r['isomeric_smiles'] for r in rows}) == len(rows)
        fixed = [r for r in rows if r['selection_mode'] == 'fixed']
        assert all(r['zinc_id'] == '' and r['source_file'] == csv_path for r in fixed)
        assert all(r['fixed_substrate_id'] for r in fixed)
    with pytest.raises(ValueError, match='total role budget'):
        select(replace(request, output_dir=str(tmp_path / 'too-small'), ene_count=1))


def test_fixed_identity_reason_and_checksum_fail_closed(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    path = tmp_path / 'fixed.csv'
    values = [('ene', 'ethene', 'C=C', 'too_many_bridgehead_atoms')]
    filename, digest = _fixed_csv(path, values)
    request = StratifiedSelectionRequest(str(source), str(tmp_path / 'selected'),
        ene_count=5, diene_count=2, minimum_per_class=0, workers=1,
        fixed_substrates_csv=filename, fixed_substrates_sha256=digest)
    with pytest.raises(ValueError, match='admission reason'):
        select(request)
    filename, digest = _fixed_csv(path, [('ene', 'one', 'C=C', 'accepted'),
                                        ('ene', 'two', '[CH2]=[CH2]', 'accepted')])
    with pytest.raises(ValueError, match='checksum'):
        select(request)
    with pytest.raises(ValueError, match='Duplicate fixed'):
        select(replace(request, fixed_substrates_sha256=digest))
    with pytest.raises(ValueError, match='both CSV and SHA256'):
        replace(request, fixed_substrates_sha256=None)


def test_named_fixed_exception_does_not_relax_stock_rules(tmp_path):
    source = tmp_path / 'source'
    _classification(source)
    metadata = json.loads((source / 'classification.json').read_text())
    metadata['screening_rules']['max_bridgehead_atoms'] = 0
    (source / 'classification.json').write_text(json.dumps(metadata))
    filename, digest = _fixed_csv(tmp_path / 'fixed.csv', [
        ('ene', 'bridged', 'C1=C[C@@H]2CC[C@H]1C2', 'too_many_bridgehead_atoms'),
    ])
    result = select(StratifiedSelectionRequest(str(source), str(tmp_path / 'selected'),
        ene_count=5, diene_count=2, minimum_per_class=0, workers=1,
        fixed_substrates_csv=filename, fixed_substrates_sha256=digest))
    assert result['screening_rules']['max_bridgehead_atoms'] == 0
    assert result['fixed_substrates']['exceptions'][0]['substrate_id'] == 'bridged'
    assert result['roles']['ene']['sampled_selected'] == 4
