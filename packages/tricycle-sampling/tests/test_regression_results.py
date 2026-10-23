"""Portable observation checks reject scientific corruption without source runs."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from tricycle_sampling.regression_results import rows, table, verify, write_json


@pytest.fixture
def package(tmp_path: Path) -> Path:
    root = tmp_path/'package'
    for name in ('data', 'inputs', 'config'):
        (root/name).mkdir(parents=True)
    truth = np.array([1.123456789, 2.987654321])
    targets = truth.astype(np.float32).astype(np.float64)
    table(root/'data/evaluation.csv', [{'path_id': str(i), 'G_T_activate': value} for i, value in enumerate(truth)])
    costs = [{'space': 'dpa-fined-rits-da', 'pair_id': str(i), 'core_hours': 1} for i in range(40)]
    table(root/'data/pair-costs.csv', costs)
    table(root/'data/cpu-accounting.csv', [{'pool': r['space'], 'pair_id': r['pair_id'],
                                          'requested_known_cpu_time_seconds': 3600} for r in costs])
    points, selections, predictions = [], [], []
    for seed in range(5):
        for index in range(40):
            pred = targets + np.array([.1, -.2])
            error = pred-targets
            point = {'space': 'dpa-fined-rits-da', 'variant': 'intelligent', 'seed': seed,
                     'round_index': index, 'sampled_pairs': index+1, 'cost': index+1,
                     'mae': np.mean(abs(error)), 'rmse': np.sqrt(np.mean(error**2)),
                     'bias': np.mean(error), 'n_gt': 2}
            selections.append({'checkpoint_index': len(points), 'variant': 'intelligent', 'seed': seed,
                               'round_index': index, 'new_ids': [str(index)]})
            points.append(point)
            predictions.append(pred)
    table(root/'data/observations.csv', points)
    with gzip.open(root/'data/acquisitions.jsonl.gz', 'wt') as handle:
        handle.write('\n'.join(json.dumps(r) for r in selections)+'\n')
    with gzip.open(root/'inputs/zero-shot-oracle.csv.gz', 'wt') as handle:
        handle.write('path_id\n')
    with gzip.open(root/'config/round-model-records.jsonl.gz', 'wt'):
        pass
    np.savez_compressed(root/'data/predictions.npz', predictions=predictions,
                        original_targets=truth, intelligent_targets=targets)
    write_json(root/'experiment.json', {'schema': 'tricycle.regression-results/v1',
                                       'trajectories': 5, 'checkpoints': 200, 'gt_paths': 2})
    return root


def test_independent_observations(package: Path) -> None:
    assert verify(package, check_inventory=False)['prediction_values'] == 400


@pytest.mark.parametrize('field,value,error', [('mae', 99, 'Metric differs'),
                                              ('cost', 99, 'Cost or acquired'),
                                              ('sampled_pairs', 99, 'Cost or acquired')])
def test_observation_tampering(package: Path, field: str, value: int, error: str) -> None:
    points = rows(package/'data/observations.csv')
    points[12][field] = str(value)
    table(package/'data/observations.csv', points)
    with pytest.raises(ValueError, match=error):
        verify(package, check_inventory=False)


def test_duplicate_acquisition(package: Path) -> None:
    path = package/'data/acquisitions.jsonl.gz'
    with gzip.open(path, 'rt') as handle:
        selected = [json.loads(line) for line in handle]
    selected[1]['new_ids'] = ['0']
    with gzip.open(path, 'wt') as handle:
        handle.write('\n'.join(json.dumps(r) for r in selected)+'\n')
    with pytest.raises(ValueError, match='Repeated sampled pair'):
        verify(package, check_inventory=False)


def test_cpu_ledger_tampering(package: Path) -> None:
    data = rows(package/'data/cpu-accounting.csv')
    data[0]['requested_known_cpu_time_seconds'] = '7200'
    table(package/'data/cpu-accounting.csv', data)
    with pytest.raises(ValueError, match='recorded known CPU'):
        verify(package, check_inventory=False)


def test_figure_checkpoint_tampering(package: Path) -> None:
    data = rows(package/'data/observations.csv')
    data[-1]['mae'] = '100'
    table(package/'data/checkpoints.csv', data)
    with pytest.raises(ValueError, match='Figure checkpoint differs'):
        verify(package, check_inventory=False)
