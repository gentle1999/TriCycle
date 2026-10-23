import json
from pathlib import Path

import numpy as np
import pytest
from tricycle_core.io import file_sha256, write_json
from tricycle_sampling.replay.published import checksum_inventory, reaccount, rows, table, verify


def package(tmp_path: Path) -> Path:
    root = tmp_path / 'report'
    table(root / 'data/evaluation.csv', [{'path_id': 'a', 'G_T_activate': 1}, {'path_id': 'b', 'G_T_activate': 2}])
    table(root / 'data/pools/autode.csv', [{'pair_id': 'p', 'materialized_sampling_cost_core_hours': 5}])
    table(root / 'data/checkpoints.csv', [
        {'cohort': cohort, 'space': 'autode', 'variant': 'intelligent', 'seed': 0, 'round_index': 0,
         'cost': 5, 'mae': 1, 'rmse': 1, 'bias': 1, 'n_gt': 2, 'sampled_pairs': 1}
        for cohort in ('chinese', 'english')])
    table(root / 'data/coverage.csv', [
        {'cohort': cohort, 'space': 'autode', 'variant': 'intelligent', 'seed': 0, 'phase': 'complete',
         'completed_checkpoints': 1, 'expected_checkpoints': 1} for cohort in ('chinese', 'english')])
    (root / 'data/selections.jsonl').write_text('\n'.join(json.dumps({'new_ids': ['p']}) for _ in range(2)) + '\n')
    np.savez_compressed(root / 'data/evaluation-predictions.npz', predictions=[[2., 3.], [2., 3.]], targets=[1., 2.])
    write_json(root / 'manifest.json', {'schema': 'tricycle.replay.published/v1', 'protocols': [],
               'evaluation_scope': [file_sha256(root / 'data/evaluation.csv')], 'trajectories': 2, 'checkpoints': 2})
    checksum_inventory(root)
    return root


def test_observations_recompute_without_source_runs(tmp_path: Path) -> None:
    root = package(tmp_path)
    assert verify(root)['prediction_values'] == 4


def cpu_ledger(root: Path, *, pair: str = 'p', hours: float = 12.0) -> Path:
    root.mkdir()
    table(root / 'pair-cpu-times.csv', [{
        'pool': 'autode', 'project_id': 'project', 'pair_id': pair,
        'requested_total_cpu_time_seconds': hours * 3600,
        'requested_known_cpu_time_seconds': hours * 3600,
        'requested_total_core_hours': hours, 'requested_missing_cpu_time_count': 1,
        'requested_file_count': 2, 'requested_cost_status': 'missing-cpu-time',
    }])
    write_json(root / 'validation.json', {'status': 'passed', 'cpu_aggregation_policy': 'sum-known-cpu-times-v1',
               'cpu_only_ledger': {'sha256': file_sha256(root / 'pair-cpu-times.csv')}})
    return root


def test_cost_revision_preserves_science_and_original_pool_with_partial_cpu_sums(tmp_path: Path) -> None:
    source = package(tmp_path)
    original_hash = file_sha256(source / 'SHA256SUMS')
    costs = cpu_ledger(tmp_path / 'cpu')
    output = tmp_path / 'revised'
    result = reaccount(source, costs, output)
    assert result['retrospective_cost_revision']
    assert file_sha256(source / 'SHA256SUMS') == original_hash
    for name in ('data/evaluation-predictions.npz', 'data/selections.jsonl', 'data/pools/autode.csv'):
        assert file_sha256(source / name) == file_sha256(output / name)
    assert [float(r['cost']) for r in rows(output / 'data/checkpoints.csv')] == [12., 12.]
    assert rows(output / 'data/accounting-pools/autode.csv')[0]['cost_was_missing'] == 'true'
    assert rows(output / 'data/pools/autode.csv')[0]['materialized_sampling_cost_core_hours'] == '5'


def test_cost_revision_counts_initialization_and_each_new_pair_once(tmp_path: Path) -> None:
    source = package(tmp_path)
    points = rows(source / 'data/checkpoints.csv')
    expanded = [dict(point, round_index=index, sampled_pairs=index + 1, cost=5 if index == 0 else 12)
                for point in points for index in range(2)]
    table(source / 'data/checkpoints.csv', expanded)
    table(source / 'data/pools/autode.csv', [
        {'pair_id': 'p', 'materialized_sampling_cost_core_hours': 5},
        {'pair_id': 'q', 'materialized_sampling_cost_core_hours': 7}])
    states = rows(source / 'data/coverage.csv')
    table(source / 'data/coverage.csv', [dict(s, completed_checkpoints=2, expected_checkpoints=2) for s in states])
    (source / 'data/selections.jsonl').write_text(''.join(json.dumps({'new_ids': [p]}) + '\n' for p in ['p', 'q'] * 2))
    np.savez_compressed(source / 'data/evaluation-predictions.npz', predictions=[[2., 3.]] * 4, targets=[1., 2.])
    manifest = json.loads((source / 'manifest.json').read_text())
    manifest['checkpoints'] = 4
    write_json(source / 'manifest.json', manifest)
    checksum_inventory(source)
    costs = cpu_ledger(tmp_path / 'cpu')
    values = rows(costs / 'pair-cpu-times.csv')
    values.append(dict(values[0], pair_id='q', requested_total_cpu_time_seconds=10800,
                       requested_known_cpu_time_seconds=10800, requested_total_core_hours=3))
    table(costs / 'pair-cpu-times.csv', values)
    receipt = json.loads((costs / 'validation.json').read_text())
    receipt['cpu_only_ledger']['sha256'] = file_sha256(costs / 'pair-cpu-times.csv')
    write_json(costs / 'validation.json', receipt)
    output = tmp_path / 'revised'
    reaccount(source, costs, output)
    assert [float(r['cost']) for r in rows(output / 'data/checkpoints.csv')] == [12., 15., 12., 15.]


@pytest.mark.parametrize('change', ['cost', 'mae', 'pool', 'selection', 'prediction', 'metadata'])
def test_cost_revision_detects_changes_even_after_refreshing_inventory(tmp_path: Path, change: str) -> None:
    source = package(tmp_path)
    output = tmp_path / 'revised'
    reaccount(source, cpu_ledger(tmp_path / 'cpu'), output)
    if change in {'cost', 'mae'}:
        values = rows(output / 'data/checkpoints.csv')
        values[0][change] = '100'
        table(output / 'data/checkpoints.csv', values)
    elif change == 'pool':
        values = rows(output / 'data/accounting-pools/autode.csv')
        values[0]['materialized_sampling_cost_core_hours'] = '100'
        table(output / 'data/accounting-pools/autode.csv', values)
    elif change == 'selection':
        (output / 'data/selections.jsonl').write_text('{"new_ids":["other"]}\n' * 2)
    elif change == 'metadata':
        value = json.loads((output / 'manifest.json').read_text())
        value['evaluation_scope'].append('modified')
        write_json(output / 'manifest.json', value)
    else:
        np.savez_compressed(output / 'data/evaluation-predictions.npz', predictions=[[2., 4.], [2., 3.]], targets=[1., 2.])
    checksum_inventory(output)
    with pytest.raises(ValueError):
        verify(output)


@pytest.mark.parametrize('pair,hours', [('wrong', 12.), ('p', -1.), ('p', float('nan'))])
def test_cost_revision_rejects_incompatible_cpu_ledger(tmp_path: Path, pair: str, hours: float) -> None:
    source = package(tmp_path)
    with pytest.raises(ValueError):
        reaccount(source, cpu_ledger(tmp_path / 'cpu', pair=pair, hours=hours), tmp_path / 'revised')


@pytest.mark.parametrize('change', ['prediction', 'cost', 'round', 'selection', 'target'])
def test_recomputed_science_detects_inconsistency_even_with_refreshed_file_hashes(tmp_path: Path, change: str) -> None:
    root = package(tmp_path)
    if change in {'prediction', 'target'}:
        np.savez_compressed(root / 'data/evaluation-predictions.npz',
                            predictions=[[2., 4.], [2., 3.]] if change == 'prediction' else [[2., 3.], [2., 3.]],
                            targets=[1., 3.] if change == 'target' else [1., 2.])
    elif change == 'selection':
        (root / 'data/selections.jsonl').write_text('{"new_ids":["p","p"]}\n{"new_ids":["p"]}\n')
    else:
        from tricycle_sampling.replay.published import rows
        values = rows(root / 'data/checkpoints.csv')
        values[0]['cost' if change == 'cost' else 'round_index'] = '10'
        table(root / 'data/checkpoints.csv', values)
    checksum_inventory(root)
    with pytest.raises(ValueError):
        verify(root)
