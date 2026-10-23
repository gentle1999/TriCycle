"""Failure-inclusive replay preserves native labels and independent evaluation."""
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from tricycle_core.toml import dump_toml
from tricycle_sampling import regression_trajectory as trajectory
from tricycle_sampling.regression_round import RegressionRoundRequest, plan_round

FIELDS = ['path_id', 'ene_id', 'diene_id', 'rxn_smiles', 'G_T_activate']


def write(path, rows, fields=FIELDS):
    path.write_bytes(trajectory.csv_bytes(rows, fields))


def row(path, index, target=''):
    return dict(path_id=path, ene_id=f'e{index}', diene_id=f'd{index}',
                rxn_smiles='C=C.C=C>>CCCC', G_T_activate=target)


@pytest.fixture
def trajectory_request(tmp_path):
    substrates = [dict(role=role, substrate_id=f'{role[0]}{i}', smiles='C=C')
                  for i in range(5) for role in ('ene', 'diene')]
    write(tmp_path / 'substrates.csv', substrates, ['role', 'substrate_id', 'smiles'])
    oracle = [row('native-0', 0, 10), row('native-1', 1, 11),
              row('native-4a', 4, 12), row('native-4b', 4, 14)]
    candidates = [row(f'prior-{i}', i) for i in range(5)] + [row('prior-4b', 4)]
    write(tmp_path / 'oracle.csv', oracle)
    write(tmp_path / 'candidates.csv', candidates)
    write(tmp_path / 'revealed.csv', oracle[:2])
    write(tmp_path / 'pool.csv', candidates[3:])
    write(tmp_path / 'evaluation.csv', [row(f'gt-{i}', i, 100 + i) for i in range(5)])
    write(tmp_path / 'initial.csv', [row('', i) for i in range(3)])
    write(tmp_path / 'costs.csv',
          [dict(ene_id=f'e{i}', diene_id=f'd{i}', core_hours=i + 1) for i in range(5)],
          ['ene_id', 'diene_id', 'core_hours'])
    base = RegressionRoundRequest(
        strategy='minot-regression-bald', revealed_csv=str(tmp_path / 'revealed.csv'),
        pool_csv=str(tmp_path / 'pool.csv'), substrates_csv=str(tmp_path / 'substrates.csv'),
        budget=1, seed=42, model={'folds': 2},
    )
    dump_toml(tmp_path / 'round.toml', asdict(base))
    return trajectory.RegressionTrajectoryRequest(
        round_request=str(tmp_path / 'round.toml'), oracle_csv=str(tmp_path / 'oracle.csv'),
        evaluation_csv=str(tmp_path / 'evaluation.csv'), costs_csv=str(tmp_path / 'costs.csv'),
        cost_provenance='Synthetic fixture: unique attempted pair costs', evaluation_points=4,
        replay_mode='historical-label-replay', candidates_csv=str(tmp_path / 'candidates.csv'),
        initial_pairs_csv=str(tmp_path / 'initial.csv'), sampling_seed=3,
    )


def fake_execute(request, output, *, evaluation_rows):
    """Exercise real collection and replay with a deterministic model double."""
    plan = plan_round(request)
    assert all(r.target is None for r in evaluation_rows)
    assert request.seed == 42
    pool = trajectory.read_csv(Path(request.pool_csv))
    selected = [trajectory.pair(pool[0])] if request.budget else []
    paths = [r['path_id'] for r in pool if trajectory.pair(r) in selected]
    output.mkdir()
    write(output / 'predictions.csv',
          [{**{k: r[k] for k in ('path_id', 'ene_id', 'diene_id')},
            'prediction': 10.0, 'member_std': 1.0} for r in pool],
          ['path_id', 'ene_id', 'diene_id', 'prediction', 'member_std'])
    write(output / 'evaluation-predictions.csv',
          [dict(path_id=r.path_id, ene_id=r.ene_id, diene_id=r.diene_id, prediction=10.0)
           for r in evaluation_rows], ['path_id', 'ene_id', 'diene_id', 'prediction'])
    (output / 'selection.json').write_text(json.dumps({
        'metadata': {'sampling_details': {}},
        'selected': [{'candidate_id': value} for value in selected],
    }))
    (output / 'selected-paths.json').write_text(json.dumps(paths))
    (output / 'run.json').write_bytes(trajectory.json_bytes({
        **plan, 'status': 'completed', 'selected_pair_ids': selected,
        'selected_path_ids': paths, 'model_record': {'fixture': True},
        'output_sha256': {p.name: trajectory.digest(p) for p in output.iterdir()},
    }))


def test_historical_replay_counts_failures_without_training_or_gt_leakage(trajectory_request, tmp_path, monkeypatch):
    monkeypatch.setattr(trajectory, 'execute_round', fake_execute)
    output = tmp_path / 'output'
    result = trajectory.run_trajectory(trajectory_request, output)
    assert result['completed_checkpoints'] == 3
    assert trajectory.verify_trajectory(output)['status'] == 'verified'
    points = trajectory.read_csv(output / 'checkpoints.csv')
    assert [int(p['sampled_pairs']) for p in points] == [3, 4, 5]
    assert [int(p['labeled_pairs']) for p in points] == [2, 2, 3]
    assert [int(p['sampled_paths']) for p in points] == [2, 2, 4]
    assert [int(p['failed_pairs']) for p in points] == [1, 2, 2]
    assert [float(p['cost']) for p in points] == [6, 10, 15]
    assert {p['seed'] for p in points} == {'3'}
    assert {float(p['mae']) for p in points} == {92.0}
    ledger = trajectory.RecordLedger(output / 'records.sqlite')
    final = ledger.read('round-0002/revealed.csv').decode()
    assert 'native-4a' in final and 'native-4b' in final
    assert 'gt-' not in final and 'prior-' not in final


@pytest.mark.parametrize('corruption', ['missing-failed-pair', 'missing-route', 'gt-training', 'pool-label'])
def test_historical_plan_rejects_incomplete_or_leaking_inputs(trajectory_request, corruption):
    base = RegressionRoundRequest.from_toml(Path(trajectory_request.round_request))
    if corruption == 'missing-failed-pair':
        path = Path(trajectory_request.costs_csv)
        rows = trajectory.read_csv(path)
        write(path, rows[:-2] + rows[-1:], list(rows[0]))
    elif corruption == 'missing-route':
        path = Path(base.pool_csv)
        rows = trajectory.read_csv(path)
        write(path, rows[:-1])
    elif corruption == 'gt-training':
        path = Path(base.revealed_csv)
        rows = trajectory.read_csv(path)
        rows[0]['G_T_activate'] = '100'
        write(path, rows)
    else:
        path = Path(base.pool_csv)
        rows = trajectory.read_csv(path)
        rows[0]['G_T_activate'] = '0'
        write(path, rows)
    with pytest.raises(ValueError):
        trajectory.plan_trajectory(trajectory_request)


def test_closed_pool_still_requires_same_native_universe(trajectory_request):
    closed = replace(trajectory_request, replay_mode='closed-pool', candidates_csv='', initial_pairs_csv='')
    with pytest.raises(ValueError, match='match the native reaction universe'):
        trajectory.plan_trajectory(closed)


def test_historical_request_roundtrip(trajectory_request, tmp_path):
    path = tmp_path / 'trajectory.toml'
    dump_toml(path, asdict(trajectory_request))
    assert trajectory.RegressionTrajectoryRequest.from_toml(path) == trajectory_request
