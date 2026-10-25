"""Unsupervised substrate selection preserves strict stock structures."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from tricycle_reactionopt.screening import SubstrateScreeningRequest, screen_substrates
from tricycle_reactionopt.substrate_selection import (
    SubstrateSelectionRequest,
    cluster_representatives,
    connectivity,
    select,
)


def test_history_is_not_a_selection_request_input():
    with pytest.raises(TypeError):
        SubstrateSelectionRequest(screening_dir='input', output_dir='out', historical_prior='history')


def test_connectivity_ignores_stereo_but_retains_charge_and_isotopes():
    assert connectivity('C/C=C/C') == connectivity('CC=CC')
    assert connectivity('C[C@H](O)F') == connectivity('CC(O)F')
    assert connectivity('[13CH3]C=C') != connectivity('CC=C')
    assert connectivity('[NH4+]') != connectivity('N')


def test_representatives_are_nearest_actual_members_to_centroids():
    x = csr_matrix(np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1], [0, 1, 1]], dtype=np.float32))
    chosen, labels, distances, centers = cluster_representatives(x, 2, seed=42, n_init=1, max_iter=30)
    for index in chosen:
        candidates = np.flatnonzero(labels == labels[index])
        expected = np.sum((x.toarray()[candidates] - centers[labels[index]]) ** 2, axis=1)
        assert np.isclose(distances[index], expected.min())


def test_complete_selection_is_unique_frozen_and_provenance_bound(tmp_path: Path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'm.smi').write_text('smiles zinc_id\nC=C 01\nC#C 02\nC=CC=C 03\n'
                                  'C1C=CC=C1 04\nc1nncnn1 05\nC=CC=C 06\n')
    screening = screen_substrates(SubstrateScreeningRequest(str(source), input_glob='*.smi'),
                                  workdir=tmp_path, output_dir=tmp_path / 'screen')
    out = tmp_path / 'selected'
    result = select(SubstrateSelectionRequest(screening['output_dir'], str(out),
                                              ene_count=2, diene_count=2, n_init=1))
    assert result['status'] == 'succeeded'
    assert result['historical_prior_used'] is False
    assert result['selection_frozen_before_historical_comparison']
    assert result['role_connectivity_pools_disjoint']
    identities = {}
    for role in ['ene', 'diene']:
        with (out / f'selected-{role}.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len({r['connectivity_smiles'] for r in rows}) == 2
        assert all(r['source_file'] == 'm.smi' and r['zinc_id'] for r in rows)
        assert result['roles'][role]['selected'] == 2
        identities[role] = {r['connectivity_smiles'] for r in rows}
        assert all(int(r['ene_site_count']) <= 2 and int(r['diene_site_count']) <= 2 for r in rows)
        if role == 'ene':
            assert all(int(r['diene_site_count']) == 0 for r in rows)
    assert not identities['ene'] & identities['diene']
    assert json.loads((out / 'selection.json').read_text())['freeze_sha256']
