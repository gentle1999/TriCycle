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
    stereoisomer_identity,
)


def test_history_is_not_a_selection_request_input():
    with pytest.raises(TypeError):
        SubstrateSelectionRequest(screening_dir='input', output_dir='out', historical_prior='history')


def test_connectivity_ignores_stereo_but_retains_charge_and_isotopes():
    assert connectivity('C/C=C/C') == connectivity('CC=CC')
    assert connectivity('C[C@H](O)F') == connectivity('CC(O)F')
    assert connectivity('[13CH3]C=C') != connectivity('CC=C')
    assert connectivity('[NH4+]') != connectivity('N')


def test_stereoisomer_identity_preserves_stereo_and_ignores_atom_maps():
    assert stereoisomer_identity('C[C@H](O)F') != stereoisomer_identity('C[C@@H](O)F')
    assert stereoisomer_identity('C/C=C/C') != stereoisomer_identity('C/C=C\\C')
    assert stereoisomer_identity('[CH3:1][C@H:2]([OH:3])[F:4]') == stereoisomer_identity('C[C@H](O)F')
    assert stereoisomer_identity('[13CH3]C=C') != stereoisomer_identity('CC=C')


def test_stereoisomers_survive_pooling_and_use_chiral_fingerprints(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from scipy.sparse import load_npz

    source = tmp_path / 'source'
    source.mkdir()
    smiles = ['C=C[C@H](F)Cl', 'C=C[C@@H](F)Cl', 'C/C=C/C', 'C/C=C\\C',
              'C=C[C@H](F)Cl', 'C=CC=C', 'C1C=CC=C1']
    (source / 's.smi').write_text('smiles zinc_id\n' + ''.join(
        f'{s} {i}\n' for i, s in enumerate(smiles)))
    scan = screen_substrates(SubstrateScreeningRequest(str(source), input_glob='*.smi'),
                            workdir=tmp_path, output_dir=tmp_path / 'screen')
    output = tmp_path / 'selected'
    result = select(SubstrateSelectionRequest(scan['output_dir'], str(output), ene_count=4,
                                              diene_count=2, n_init=1))
    with (output / 'selected-ene.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({r['isomeric_smiles'] for r in rows}) == 4
    assert len({r['connectivity_smiles'] for r in rows}) == 2
    assert sorted(int(r['source_rows']) for r in rows) == [1, 1, 1, 2]
    assert result['roles']['ene']['eligible_stereoisomer_count'] == 4
    assert result['roles']['ene']['eligible_connectivity_count'] == 2
    assert result['fingerprint']['includeChirality']
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=True)
    expected = np.array([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(r['isomeric_smiles']))
                         for r in rows])
    assert np.array_equal(load_npz(output / 'selected-ene-ecfp6.npz').toarray(), expected)
    assert len(np.unique(expected, axis=0)) == 4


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
        assert len(rows) == len({r['isomeric_smiles'] for r in rows}) == 2
        assert all(r['source_file'] == 'm.smi' and r['zinc_id'] for r in rows)
        assert result['roles'][role]['selected'] == 2
        identities[role] = {r['connectivity_smiles'] for r in rows}
        assert all(int(r['ene_site_count']) + int(r['diene_site_count']) == 1 for r in rows)
        if role == 'ene':
            assert all(int(r['diene_site_count']) == 0 for r in rows)
    assert not identities['ene'] & identities['diene']
    assert json.loads((out / 'selection.json').read_text())['freeze_sha256']
