"""GT-free preparation and seed launch gating use only operational evidence."""
import json
import zipfile

import pytest
from tricycle_core.asset_store import resolve_tree
from tricycle_core.io import file_sha256
from tricycle_core.toml import dump_toml
from tricycle_sampling.replay import campaign, runtime_records


@pytest.mark.parametrize('protocol', ['autonomous-mae-v1', 'autonomous-core-hours-mae-v3'])
@pytest.mark.parametrize('evaluate_gt', [False, True])
def test_prepare_without_gt_readiness_and_stage_selected_labels(tmp_path, monkeypatch, evaluate_gt, protocol):
    common = tmp_path / 'baseline/bohr-input/dpa-fined-rits-da/common'
    common.mkdir(parents=True)
    labels = [dict(path_id=f'p{i}', source_mapped_reaction_id=f'p{i}', source_row_index=i,
                   rxn_smiles='C=C.C=CC=C>>C1=CCCCC1', G_T_activate=i+1,
                   ene_id=str(i).zfill(12), diene_id='000000000000', prod_id=0)
              for i in range(1600)]
    pool = [{'pair_id': campaign.pair(r), 'materialized_sampling_cost_core_hours': 1} for r in labels]
    campaign.write_table(common / 'pair-pool.csv', pool)
    campaign.write_table(common / 'project-labels.csv', labels)
    prior = tmp_path / 'prior.csv'
    campaign.write_table(prior, [{**r, 'G_T_activate': 0} for r in labels])
    initial = tmp_path / 'initial.csv'
    campaign.write_table(initial, pool[:40])
    archive = tmp_path / 'baseline.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('seed/trajectory.json', json.dumps({'training_epochs': 300}))
    readiness = {
        'experiment_mode': 'historical-label-replay', 'project': 'dpa-fined-rits-da',
        'baseline_run': str(tmp_path / 'baseline'),
        'initial_sets': {'0': {'seed': 0, 'initial_csv': str(initial),
                              'initial_csv_sha256': file_sha256(initial),
                              'pair_ids': [r['pair_id'] for r in pool[:40]],
                              'source_archive': str(archive), 'source_member': 'seed/round-0000/file'}},
    }
    if evaluate_gt:
        gt = tmp_path / 'gt.csv'
        campaign.write_table(gt, [{**r, 'G_T_activate': 999999} for r in labels])
        readiness['evaluation'] = {'ground_truth_path': str(gt), 'ground_truth_sha256': file_sha256(gt)}
    dump_toml(tmp_path / 'readiness.toml', readiness)
    environment = {'image': 'test', 'machine_type': 'test'}
    monkeypatch.setattr(campaign, 'stage_sar_runtime', lambda *a: {'source_revision': 'test', 'environment': environment})
    monkeypatch.setattr(runtime_records, 'initialize', lambda *a: None)
    config = {'experiment_id': 'no-gt-test', 'readiness': str(tmp_path / 'readiness.toml'),
              'evaluate_gt': evaluate_gt, 'asset_store': str(tmp_path / 'store'), 'bohr': environment,
              'decision_protocol': {'name': protocol, 'feedback': True,
                                    **({'evaluation_budgets_core_hours': [100, 200]} if protocol.endswith('v3') else {})},
              'prior_structures': {'path': str(prior), 'sha256': file_sha256(prior)}}
    dump_toml(tmp_path / 'request.toml', config)
    root = campaign.prepare(tmp_path / 'request.toml', tmp_path / 'run')
    frozen = campaign.read(root / 'experiment.json')
    from tricycle_sar.rxnresid import sampling_training_recipe
    assert frozen['training'] == sampling_training_recipe()
    assert frozen['baseline_training_epochs'] == 300
    private = resolve_tree(frozen['asset_references']['private'])
    assert (private / 'evaluation.csv').exists() == evaluate_gt
    assert ('evaluation_sha256' in frozen) == evaluate_gt
    state = campaign.read(root / 'seed-00/state.json')
    current = campaign.stage_round(root, root / 'seed-00', state, frozen)
    from tricycle_sampling.replay.inputs import input_file
    request = campaign.read(input_file(current, 'request.json'))
    assert request['training'] == frozen['training']
    assert ('evaluation.csv' in request['input_hashes']) == evaluate_gt
    assert ('evaluation_sha256' in request) == evaluate_gt
    training = campaign.table(input_file(current, 'training.csv'))
    assert {campaign.pair(r) for r in training} == set(state['selected_ids'])
    if protocol.endswith('v3'):
        assert 'validation_panels' not in frozen
        assert 'validation_pair_ids' not in request
    else:
        assert set(frozen['validation_panels']['0']) <= set(state['selected_ids'])
    assert all(float(r['G_T_activate']) == 0 for r in campaign.table(input_file(current, 'candidates.csv')))


def test_no_gt_pilot_gate_advances_on_completed_round(tmp_path, monkeypatch):
    root, seed = tmp_path, tmp_path / 'seed-01'
    seed.mkdir()
    state = {'seed': 1, 'phase': 'analyze', 'round': 0, 'selected_ids': ['a'],
             'new_ids': ['a'], 'failures': 0, 'revision': 0}
    campaign.save(seed / 'state.json', state)
    campaign.save(root / 'experiment.json', {'evaluate_gt': False, 'rollout': {'pilot_evaluations': 3}, 'round_count': 40})
    campaign.save(root / 'experiment-hash.json', {'sha256': file_sha256(root / 'experiment.json')})
    calls = []
    monkeypatch.setattr(campaign, 'analyze', lambda *a: calls.append(a))
    gateway = object()
    waiting = campaign.tick(root, seed, gateway, allow_submit=False)
    assert waiting['waiting_for_pilot'] and not calls
    campaign.save(root / 'seed-00/round-0002/round-summary.json', {'round_index': 2})
    resumed = campaign.tick(root, seed, gateway, allow_submit=False)
    assert resumed['phase'] == 'agent' and calls
    assert 'waiting_for_pilot' not in resumed
