"""Protect molecular roles, source provenance and pair weighting in projections."""

import numpy as np
import pytest

from analysis.literature.projections import (
    canonical_smiles,
    group_pairs,
    pair_fingerprints,
    retained_pair_subset,
    source_categories,
    source_type,
)
from analysis.literature.retained_release import computational_records, publication_scope


def test_retained_subset_removes_excluded_provenance_and_keeps_saved_pair_indices():
    original = [record('excluded', sources='excluded-source'),
                record('kept', data_type='Experimental', sources='kept-source'),
                record('other', ene_smiles='CC=C')]
    pairs, _ = group_pairs(original)
    selected, indices = retained_pair_subset(pairs, [
        {**original[1], 'catalyst_only_eligibility': 'include_data'},
    ])
    assert len(selected) == 1
    assert pairs[indices[0]]['pair_id'] == selected[0]['pair_id']
    assert selected[0]['record_ids'] == ['kept']
    assert selected[0]['sources'] == ['kept-source']
    assert selected[0]['source_types'] == ['Experimental']
    assert selected[0]['observation_count'] == 1
    for decision in ['candidate_input_only', 'catalyst_confirmation_pending']:
        with pytest.raises(ValueError, match='Only included'):
            retained_pair_subset(pairs, [{**original[1], 'catalyst_only_eligibility': decision}])
    with pytest.raises(ValueError, match='Duplicate'):
        kept = {**original[1], 'catalyst_only_eligibility': 'include_data'}
        retained_pair_subset(pairs, [kept, kept])


def record(identifier, **changes):
    return {
        'record_id': identifier, 'data_type': 'Computed',
        'evidence_status': 'reported_concerted_uncatalyzed',
        'verification_status': 'Accepted in prior inventory',
        'ene_smiles': 'C=C', 'diene_smiles': 'C=CC=C',
        'sources': 'https://doi.org/source-a', **changes,
    }


def test_computational_release_excludes_experiments_and_trims_shared_pair_sources():
    rows = [
        record('qm', sources='computed-paper'),
        record('exp', data_type='Experimental', sources='experiment-paper'),
        record('kinetics', method_and_reference='Experimental kinetics compilation'),
        record('input', evidence_status='enumerated_input_not_verified_computation'),
        record('pending', catalyst_only_eligibility='catalyst_confirmation_pending'),
        record('catalytic', catalyst_only_eligibility='exclude_catalytic'),
        record('exp-only', data_type='Experimental', ene_smiles='CC=C'),
    ]
    rows = [{'catalyst_only_eligibility': 'include_data', **row} for row in rows]
    kept = computational_records(rows)
    assert [row['record_id'] for row in kept] == ['qm']
    pairs, _ = group_pairs(rows)
    subset, _ = retained_pair_subset(pairs, kept)
    assert len(subset) == 1
    assert subset[0]['sources'] == ['computed-paper']
    assert subset[0]['source_types'] == ['Computed']
    assert subset[0]['record_ids'] == ['qm']
    assert 'source_category' not in rows[0]


def test_publication_filter_counts_pairs_after_exclusive_earliest_attribution():
    rows = [{**record(str(i), sources='early\nlater\narchive'),
             'catalyst_only_eligibility': 'include_data'} for i in range(21)]
    rows += [{**record(f'small-{i}', sources='small\nlater'),
              'catalyst_only_eligibility': 'include_data'} for i in range(20)]
    # Repeated calculations of one pair must not raise the small paper above 20.
    rows.append({**rows[-1], 'record_id': 'repeat'})
    pairs = [{'pair_id': row['record_id'], 'record_ids': [row['record_id']]} for row in rows[:-1]]
    pairs[-1]['record_ids'].append('repeat')
    bibliography = [{'identifier': key, 'title': key, 'year': year, 'kind': 'publication'}
                    for key, year in [('early', 2000), ('small', 2001), ('later', 2002)]]
    kept, decisions, assignments = publication_scope(rows, pairs, bibliography,
        {'minimum_pairs': 21, 'publication_dates': {}})
    assert len(kept) == 21
    assert all(row['sources'] == 'early\narchive' for row in kept)
    assert {row['identifier']: row['attributed_pairs'] for row in decisions} == {
        'early': 21, 'small': 20, 'later': 0}
    assert all(row['primary_publication'] != 'later' for row in assignments)
    assert rows[0]['sources'] == 'early\nlater\narchive'


def test_shared_same_year_records_require_unambiguous_dates():
    rows = [{**record('shared', sources='a\nz'), 'catalyst_only_eligibility': 'include_data'}]
    pairs = [{'pair_id': 'pair', 'record_ids': ['shared']}]
    bibliography = [{'identifier': key, 'title': key, 'year': 2022, 'kind': 'publication'} for key in ('a', 'z')]
    policy: dict = {'minimum_pairs': 1, 'publication_dates': {}}
    with pytest.raises(ValueError, match='verified publication dates'):
        publication_scope(rows, pairs, bibliography, policy)
    policy['publication_dates'] = {'a': {'date': '2022-06-15'}, 'z': {'date': '2022-02-25'}}
    kept, _, _ = publication_scope(rows, pairs, bibliography, policy)
    assert kept[0]['sources'] == 'z'
    policy['publication_dates']['a']['date'] = '2022-02-25'
    with pytest.raises(ValueError, match='tied'):
        publication_scope(rows, pairs, bibliography, policy)


def test_pair_deduplication_preserves_all_observations_and_overlapping_types():
    rows = [record('a'), record('b', data_type='Experimental', sources='https://doi.org/source-b'),
            record('c', evidence_status='enumerated_input_not_verified_computation')]
    pairs, omitted = group_pairs(rows)
    assert not omitted and len(pairs) == 1
    assert pairs[0]['record_ids'] == ['a', 'b', 'c']
    assert pairs[0]['observation_count'] == 3
    assert pairs[0]['source_type'] == 'Experimental + Computed + Enumerated input'
    assert pairs[0]['sources'] == ['https://doi.org/source-a', 'https://doi.org/source-b']
    assert source_categories(pairs[0]) == ('Experimental', 'Computed')


def test_enumerated_inputs_share_the_computational_source_color():
    assert source_categories({'source_types': ['Enumerated input']}) == ('Computed',)
    assert source_categories({'source_types': ['Computed', 'Enumerated input']}) == ('Computed',)
    assert source_categories({'source_types': ['Experimental']}) == ('Experimental',)


def test_experimental_kinetics_are_not_classified_by_the_export_container():
    for method in ['Experimental kinetics compilation', 'Literature kinetics compilation',
                   'Source kinetics dataset']:
        assert source_type(record('kinetics', method_and_reference=method)) == 'Experimental'
    assert source_type(record('quantum', method_and_reference='M06-2X/def2-TZVP')) == 'Computed'


def test_missing_source_graph_is_not_filled_from_a_parseable_compound_code():
    pairs, omitted = group_pairs([record('label', ene='C', ene_smiles=None)])
    assert not pairs
    assert omitted[0]['reason'] == 'Missing source-bound ene or diene SMILES'


def test_intramolecular_and_source_issue_records_do_not_create_artificial_pairs():
    pairs, omitted = group_pairs([
        record('intra', whole_reactant='C=CCCC=CC=C'),
        record('issue', data_type='Source issue'), record('bad', ene_smiles='invalid molecular name'),
    ])
    assert not pairs
    assert len(omitted) == 3
    assert len({x['reason'] for x in omitted}) == 3


def test_atom_maps_do_not_split_pairs_and_source_stereo_is_preserved():
    assert canonical_smiles('[CH2:1]=[CH2:2]') == canonical_smiles('C=C')
    assert canonical_smiles('F/C=C/F') != canonical_smiles('F/C=C\\F')
    pairs, omitted = group_pairs([record('a'), record('b', ene_smiles='[CH2:1]=[CH2:2]')])
    assert len(pairs) == 1 and not omitted


def test_ecfp6_pair_encoding_keeps_roles_and_stereochemistry_distinct():
    pairs = [
        {'ene_smiles': 'C=C', 'diene_smiles': 'C=CC=C'},
        {'ene_smiles': 'C=CC=C', 'diene_smiles': 'C=C'},
        {'ene_smiles': 'F/C=C/F', 'diene_smiles': 'C=CC=C'},
        {'ene_smiles': 'F/C=C\\F', 'diene_smiles': 'C=CC=C'},
    ]
    x = pair_fingerprints(pairs)
    assert x.shape == (4, 4096) and x.dtype == np.uint8
    assert np.array_equal(x[0, :2048], x[1, 2048:])
    assert np.array_equal(x[0, 2048:], x[1, :2048])
    assert not np.array_equal(x[0], x[1])
    assert not np.array_equal(x[2], x[3])
