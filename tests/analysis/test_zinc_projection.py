"""History can be accessed only after an independent selection is frozen."""

import csv
import json

import pytest

from analysis.literature.zinc_projection import prepare


@pytest.mark.parametrize('stratified', [False, True])
def test_projection_keeps_stereo_pairs_and_measures_coverage_without_stereo(tmp_path, stratified):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from tricycle_reactionopt.screening import SubstrateScreeningRequest, screen_substrates
    from tricycle_reactionopt.substrate_selection import (
        SubstrateSelectionRequest,
        connectivity,
        select,
        stereoisomer_identity,
    )

    from analysis.literature.projections import write_csv

    source = tmp_path / 'source'
    source.mkdir()
    enes = ['C=C[C@H](F)Cl', 'C=C[C@@H](F)Cl', 'C/C=C/C', 'C/C=C\\C']
    (source / 's.smi').write_text('smiles zinc_id\n' + ''.join(
        f'{s} {i}\n' for i, s in enumerate(enes + ['C=CC=C', 'C1C=CC=C1'])))
    scan = screen_substrates(SubstrateScreeningRequest(str(source), input_glob='*.smi'),
                            workdir=tmp_path, output_dir=tmp_path / 'screen')
    selection = tmp_path / 'selected'
    select(SubstrateSelectionRequest(scan['output_dir'], str(selection), ene_count=4,
                                     diene_count=2, n_init=1))
    if stratified:
        from tricycle_reactionopt.classify_substrates import ClassificationRequest, classify
        from tricycle_reactionopt.stratified_substrate_selection import (
            StratifiedSelectionRequest,
        )
        from tricycle_reactionopt.stratified_substrate_selection import (
            select as select_stratified,
        )

        classified = tmp_path / 'classified'
        classify(ClassificationRequest(str(selection), str(classified), workers=1))
        selection = tmp_path / 'stratified'
        select_stratified(StratifiedSelectionRequest(str(classified), str(selection),
            ene_count=4, diene_count=2, minimum_per_class=1, workers=1))
    history = tmp_path / 'history'
    history.mkdir()
    raw = [{'pair_id': f'H{i}', 'ene_smiles': s, 'diene_smiles': 'C=CC=C',
            'source_types': ['Computed'], 'record_ids': [f'R{i}']}
           for i, s in enumerate(enes + ['C=CC(F)Cl', 'CC=CC'])]
    history_pairs = history / 'source-pairs.json'
    history_pairs.write_text(json.dumps(raw))
    keys = sorted({connectivity(stereoisomer_identity(s)) for s in enes})
    pairs = [{'ene_connectivity': key, 'diene_connectivity': 'C=CC=C',
              'source_types': ['Computed'], 'record_ids': [], 'original_pair_ids': []}
             for key in keys]
    write_csv(history / 'historical-connectivity-pairs.csv', pairs, list(pairs[0]))
    molecules = [{'role': 'ene', 'connectivity_smiles': key} for key in keys]
    molecules.append({'role': 'diene', 'connectivity_smiles': 'C=CC=C'})
    write_csv(history / 'historical-connectivity-substrates.csv', molecules, list(molecules[0]))
    output = tmp_path / 'projection'
    prepare(selection, history, output, samples=8, history_pairs=history_pairs)
    data = json.loads((output / 'preparation.json').read_text())
    projected = json.loads((output / 'pairs.json').read_text())
    assert sum(r['zinc_sample'] for r in projected) == 8
    assert data['all_historical_stereochemical_pairs'] == 6
    assert data['all_historical_connectivity_pairs'] == 2
    assert data['sampled_zinc_pairs_also_historical'] == 4
    assert data['historical_pair_availability_in_frozen_selection'] == 2
    assert data['joint_unique_pairs'] == 10
    assert data['fingerprint']['includeChirality']
    assert data['molecule_connectivity_coverage']['ene']['present_in_frozen_selection'] == 2
    assert data['molecule_connectivity_coverage']['ene']['available_in_screened_stock'] == 2
    assert data['molecule_connectivity_coverage']['diene']['available_in_screened_stock'] == 1
    if stratified:
        assert not list(selection.glob('*-pool.sqlite'))
        assert len(data['inventory_source_bindings']) == 2
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=True)
    fingerprints = np.load(output / 'fingerprints.npz')['ecfp6']
    for i, row in enumerate(projected):
        assert np.array_equal(fingerprints[i, :2048],
                              generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(row['ene_smiles'])))
    with (output / 'ene-historical-similarity.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 4


def test_projection_rejects_historical_prior_before_reading_history(tmp_path):
    selection = tmp_path / 'selected'
    selection.mkdir()
    (selection / 'selection.json').write_text(json.dumps({
        'status': 'succeeded', 'historical_prior_used': True,
    }))
    with pytest.raises(ValueError, match='history-independent'):
        prepare(selection, tmp_path / 'nonexistent-history', tmp_path / 'out', samples=1)


def test_projection_requires_frozen_selection_before_reading_history(tmp_path):
    selection = tmp_path / 'selected'
    selection.mkdir()
    (selection / 'selection.json').write_text(json.dumps({
        'status': 'succeeded', 'historical_prior_used': False,
        'selection_frozen_before_historical_comparison': False,
    }))
    with pytest.raises(ValueError, match='not frozen'):
        prepare(selection, tmp_path / 'nonexistent-history', tmp_path / 'out', samples=1)
