"""Export and independently verify compact mixed-SAR sampling observations.

The verification CLI needs only Python and NumPy; export uses workspace adapters.
No training, platform access, or model checkpoint loading occurs.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def table(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def identity(point: dict) -> tuple:
    return point['variant'], int(point['seed']), int(point['round_index'])


def export(baseline_sources: list[dict], sampling: Path, output: Path, *, substrates_csv: Path) -> dict:
    """Freeze actual observations and configurations, preserving all target precision."""
    from tricycle_core.record_ledger import RecordLedger

    from .regression_trajectory import verify_trajectory
    from .replay.published import asset_file
    from .replay.published import verify as verify_published

    output.mkdir(parents=True, exist_ok=False)
    for name in ('data', 'config', 'inputs', 'provenance'):
        (output/name).mkdir()
    published_check = verify_published(sampling)
    ground_truth = rows(sampling/'data/evaluation.csv')
    shutil.copyfile(sampling/'data/evaluation.csv', output/'data/evaluation.csv')
    gt_ids = [r['path_id'] for r in ground_truth]
    truth = np.array([float(r['G_T_activate']) for r in ground_truth])
    points, acquisitions, predictions, trajectory_sources = [], [], [], []
    original_runs, configurations = [], {}
    shared_input_hashes = {}
    with gzip.open(output/'config/round-model-records.jsonl.gz', 'wt') as per_round:
        for source in baseline_sources:
            result = Path(source['results'])
            check = verify_trajectory(result)
            run = read(result/'run.json')
            ledger = RecordLedger(result/'records.sqlite')
            variant, seed = check['strategy'], run['sampling_seed']
            original_runs.append({'variant': variant, 'seed': seed, 'run': run})
            trajectory_sources.append({'variant': variant, 'seed': seed, 'verification': check,
                                       'run_sha256': sha(result/'run.json'), 'original_path': str(result),
                                       'output_sha256': run['output_sha256']})
            for name in ('candidates', 'oracle', 'costs', 'evaluation'):
                data = ledger.read(f'inputs/{name}.csv')
                digest = hashlib.sha256(data).hexdigest()
                if shared_input_hashes.setdefault(name, digest) != digest:
                    raise ValueError(f'Baseline shared input differs: {name}')
                dest = output/f'inputs/zero-shot-{name}.csv.gz'
                if not dest.exists():
                    dest.write_bytes(gzip.compress(data, mtime=0))
            oracle_rows = list(csv.DictReader(io.StringIO(ledger.read('inputs/oracle.csv').decode())))
            oracle_indices = {r['path_id']: i for i, r in enumerate(oracle_rows)}
            init = ['+'.join(json.loads(pair)) for pair in run['initial_pair_ids']]
            local = rows(result/'checkpoints.csv')
            for index, point in enumerate(local):
                point = {**point, 'space': 'rits-zero-shot-da', 'cohort': 'regression-baseline'}
                points.append(point)
                acquisitions.append({'new_ids': init})
                prefix = f'round-{index:04d}'
                predicted = list(csv.DictReader(io.StringIO(ledger.read(f'{prefix}/evaluation-predictions.csv').decode())))
                values = {r['path_id']: float(r['prediction']) for r in predicted}
                if set(values) != set(gt_ids) or len(predicted) != len(gt_ids):
                    raise ValueError('Baseline GT prediction coverage differs')
                predictions.append([values[key] for key in gt_ids])
                rr = json.loads(ledger.read(f'{prefix}/run.json'))
                selection = json.loads(ledger.read(f'{prefix}/selection.json'))
                init = ['+'.join(json.loads(pair)) for pair in selection['selected_pair_ids']]
                model_record = dict(rr['model_record'])
                record_hash = hashlib.sha256(json.dumps(model_record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                if 'cv_path_ids' in model_record:
                    model_record['cv_path_indices'] = [[oracle_indices[x] for x in fold]
                                                      for fold in model_record.pop('cv_path_ids')]
                if 'training_path_ids' in model_record:
                    model_record['training_path_indices'] = [oracle_indices[x] for x in model_record.pop('training_path_ids')]
                per_round.write(json.dumps({'variant': variant, 'seed': seed, 'round_index': index,
                                            'model_record': model_record, 'decoded_model_record_sha256': record_hash,
                                            'selection_parameters': selection['details'].get('parameters', {}),
                                            'original_selection_sha256': hashlib.sha256(ledger.read(f'{prefix}/selection.json')).hexdigest()},
                                           separators=(',', ':'))+'\n')
                if variant not in configurations:
                    request = rr['request']
                    configurations[variant] = {
                        'space': 'rits-zero-shot-da', 'model_seed': run['model_seed'],
                        'sampling_seeds': [0, 1, 2, 3, 4], 'evaluation_checkpoints': 40,
                        'initial_attempted_pairs': len(run['initial_pair_ids']),
                        'pairs_per_round': request['budget'], 'model': request['model'],
                        'acquisition': request['acquisition'], 'protocol': rr['protocol'],
                        'training': rr['training'], 'update_policy': run['update_policy'],
                        'target': rr['target'], 'units': rr['units'], 'label_policy': rr['label_policy'],
                        'execution_binding': rr['execution_binding'], 'environment': rr['environment'],
                        'source_hashes': rr['source_hashes'], 'literature_sources': rr['literature_sources'],
                        'inputs': {k: f'inputs/zero-shot-{k}.csv.gz' for k in shared_input_hashes},
                        'seed_initialization': 'data/acquisitions.jsonl.gz, round_index=0',
                        'actual_round_fit_records': 'config/round-model-records.jsonl.gz',
                    }
                    original = run['round_plan']['request']['substrates_csv']
                    if sha(substrates_csv) != run['round_plan']['inputs'][original]:
                        raise ValueError('Supplied substrate table differs from the recorded binding')
                    dest = output/'inputs/zero-shot-substrates.csv.gz'
                    dest.write_bytes(gzip.compress(substrates_csv.read_bytes(), mtime=0))
                    configurations[variant]['inputs']['substrates_csv'] = dest.relative_to(output).as_posix()
            if init:
                raise ValueError('Final acquisition has no subsequent checkpoint')
    for variant, config in configurations.items():
        write_json(output/f'config/{variant}.json', config)
    with gzip.open(output/'provenance/recorded-baseline-runs.jsonl.gz', 'wt') as handle:
        for record in original_runs:
            handle.write(json.dumps(record, separators=(',', ':'))+'\n')
    published_points = rows(sampling/'data/checkpoints.csv')
    published_selections = [json.loads(line) for line in (sampling/'data/selections.jsonl').read_text().splitlines()]
    indices = [i for i, r in enumerate(published_points) if r['cohort'] == 'english'
               and r['space'] == 'dpa-fined-rits-da' and r['variant'] == 'intelligent']
    index_map = {}
    with np.load(sampling/'data/evaluation-predictions.npz', allow_pickle=False) as data:
        rounded_truth = data['targets'].copy()
        for i in indices:
            index_map[i] = len(points)
            points.append(published_points[i])
            acquisitions.append(published_selections[i])
            predictions.append(data['predictions'][i].copy())
    conf_path = sampling/'protocols/english/dpa-fined-rits-da/intelligent.json'
    intelligent = read(conf_path)
    shutil.copyfile(conf_path, output/'config/intelligent.json')
    # The recorded architecture defaults are essential experimental configuration.
    architecture = asset_file(intelligent['asset_references']['assets'], 'rxnresid/configs/rxnresid.yaml')
    if sha(architecture) != intelligent['assets_hashes']['rxnresid/configs/rxnresid.yaml']:
        raise ValueError('RxnResid architecture binding differs')
    shutil.copyfile(architecture, output/'config/rxnresid.yaml')
    for source_path, name in ((sampling/'data/labels/dpa-fined-rits-da.csv', 'dpa-training-labels.csv.gz'),
                              (sampling/'data/pools/dpa-fined-rits-da.csv', 'dpa-original-candidate-pool.csv.gz'),
                              (sampling/'data/prior/dpa-fined-rits-da/prior-structures.csv', 'dpa-prior-structures.csv.gz'),
                              (sampling/'data/prior/dpa-fined-rits-da/route-id-vocabulary.json', 'dpa-route-id-vocabulary.json.gz')):
        if name == 'dpa-route-id-vocabulary.json.gz' and 'route-id-vocabulary.json' not in intelligent['assets_hashes']:
            continue
        (output/'inputs'/name).write_bytes(gzip.compress(source_path.read_bytes(), mtime=0))
    with gzip.open(sampling/'decision-records.jsonl.gz', 'rt') as source, \
            gzip.open(output/'config/intelligent-decision-records.jsonl.gz', 'wt') as target:
        decisions = 0
        for line in source:
            record = json.loads(line)
            if record['checkpoint_index'] in index_map:
                record['checkpoint_index'] = index_map[record['checkpoint_index']]
                target.write(json.dumps(record, ensure_ascii=False, separators=(',', ':'))+'\n')
                decisions += 1
    costs = []
    for space in ('rits-zero-shot-da', 'dpa-fined-rits-da'):
        for r in rows(sampling/f'data/accounting-pools/{space}.csv'):
            costs.append({'space': space, 'pair_id': r['pair_id'], 'ene_id': r['ene_id'],
                          'diene_id': r['diene_id'], 'core_hours': r['materialized_sampling_cost_core_hours'],
                          'missing_cpu_entries': r['requested_missing_cpu_time_count']})
    table(output/'data/pair-costs.csv', costs)
    cpu = [r for r in rows(sampling/'accounting/cpu/pair-cpu-times.csv')
           if r['pool'] in ('rits-zero-shot-da', 'dpa-fined-rits-da')]
    table(output/'data/cpu-accounting.csv', cpu)
    fields = ['space', 'cohort', 'variant', 'seed', 'round_index', 'sampled_pairs', 'cost',
              'mae', 'rmse', 'bias', 'n_gt', 'sampled_paths', 'labeled_pairs', 'failed_pairs', 'sar_seconds']
    table(output/'data/observations.csv', [{k: p.get(k, '') for k in fields} for p in points])
    with gzip.open(output/'data/acquisitions.jsonl.gz', 'wt') as handle:
        for i, (point, selection) in enumerate(zip(points, acquisitions, strict=True)):
            handle.write(json.dumps({'checkpoint_index': i, 'variant': point['variant'],
                                    'seed': int(point['seed']), 'round_index': int(point['round_index']),
                                    'new_ids': selection['new_ids']}, separators=(',', ':'))+'\n')
    np.savez_compressed(output/'data/predictions.npz', predictions=np.asarray(predictions, dtype=np.float64),
                        original_targets=truth, intelligent_targets=rounded_truth)
    write_json(output/'provenance/sources.json', {'baselines': trajectory_sources,
               'intelligent': {'source': str(sampling.resolve()), 'inventory_sha256': sha(sampling/'SHA256SUMS'),
                               'verification': published_check, 'selected_checkpoint_indices': indices}})
    summary = {'schema': 'tricycle.regression-results/v1', 'trajectories': 25, 'checkpoints': len(points),
               'gt_paths': len(gt_ids), 'intelligent_decision_records': decisions,
               'cost_policy': read(sampling/'manifest.json')['cost'],
               'model_record_path_encoding': 'cv_path_indices and training_path_indices are zero-based rows in inputs/zero-shot-oracle.csv.gz; decode to cv_path_ids/training_path_ids before checking recorded hashes.',
               'prediction_layout': 'Rows follow data/observations.csv; columns follow data/evaluation.csv.',
               'metric_target': 'Original GT for regression baselines; recorded worker targets for intelligent sampling.',
               'scope': 'Recompute scientific observations and redraw; not a model retraining bundle.',
               'omissions': ['model weights', 'installed environments', 'raw worker logs', 'full rejected candidate scores'],
               'limitations': ['Different proxy spaces and SAR models; not an acquisition-only comparison.',
                              'Fixed GT space includes structural training overlap.',
                              'DPA cost sums known contributions; 67 file CPU timings are unavailable.']}
    write_json(output/'experiment.json', summary)
    return summary


def verify(root: Path, *, check_inventory: bool = True) -> dict:
    """Recompute errors and cost chronology using only exported files and NumPy."""
    if check_inventory:
        manifest = read(root/'manifest.json')
        for name, digest in manifest['files'].items():
            path = root/name
            if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or sha(path) != digest:
                raise ValueError(f'Package checksum differs: {name}')
    spec = read(root/'experiment.json')
    if spec['schema'] != 'tricycle.regression-results/v1':
        raise ValueError('Unsupported scientific result schema')
    points, gt = rows(root/'data/observations.csv'), rows(root/'data/evaluation.csv')
    with gzip.open(root/'data/acquisitions.jsonl.gz', 'rt') as handle:
        selections = [json.loads(line) for line in handle]
    with np.load(root/'data/predictions.npz', allow_pickle=False) as arrays:
        prediction = arrays['predictions']
        original, intelligent = arrays['original_targets'], arrays['intelligent_targets']
    truth = np.array([float(r['G_T_activate']) for r in gt])
    if (prediction.shape != (len(points), len(gt)) or len(points) != len(selections)
            or not np.array_equal(truth, original)
            or not (np.array_equal(intelligent, truth.astype(np.float32).astype(np.float64))
                    or np.array_equal(intelligent, truth)) or not np.isfinite(prediction).all()):
        raise ValueError('Prediction/target shape, precision or finite-value mismatch')
    costs = {(r['space'], r['pair_id']): float(r['core_hours']) for r in rows(root/'data/pair-costs.csv')}
    cpu = {(r['pool'], r['pair_id']): r for r in rows(root/'data/cpu-accounting.csv')}
    for key, cost in costs.items():
        if key not in cpu or not math.isclose(cost, float(cpu[key]['requested_known_cpu_time_seconds'])/3600, rel_tol=0, abs_tol=1e-8):
            raise ValueError('Pair cost differs from recorded known CPU time')
    selected, counts = defaultdict(set), defaultdict(int)
    initial = {}
    maximum_metric_delta = 0.0
    for i, (point, selection) in enumerate(zip(points, selections, strict=True)):
        variant, seed, index = identity(point)
        key = variant, seed
        if index != counts[key] or selection['checkpoint_index'] != i or identity(selection) != identity(point):
            raise ValueError('Noncontiguous or misaligned selection record')
        new = selection['new_ids']
        if len(new) != len(set(new)) or selected[key].intersection(new):
            raise ValueError('Repeated sampled pair')
        selected[key].update(new)
        counts[key] += 1
        if index == 0:
            initial[key] = set(new)
        cost = math.fsum(costs[point['space'], pair] for pair in selected[key])
        if len(selected[key]) != int(point['sampled_pairs']) or not math.isclose(cost, float(point['cost']), rel_tol=0, abs_tol=1e-6):
            raise ValueError('Cost or acquired pair count differs')
        target = intelligent if variant == 'intelligent' else original
        error = prediction[i]-target
        measured = {'mae': np.mean(np.abs(error)), 'rmse': np.sqrt(np.mean(error**2)), 'bias': np.mean(error)}
        if int(point['n_gt']) != len(gt):
            raise ValueError('GT count differs')
        for field, value in measured.items():
            delta = abs(float(value)-float(point[field]))
            maximum_metric_delta = max(maximum_metric_delta, delta)
            if delta > 2e-12:
                raise ValueError(f'Metric differs: {field}')
    if len(counts) != spec['trajectories'] or len(points) != spec['checkpoints'] or len(gt) != spec['gt_paths']:
        raise ValueError('Declared coverage differs')
    if any(n != 40 for n in counts.values()):
        raise ValueError('Incomplete trajectory')
    for variant in {k[0] for k in counts}:
        if {s for v, s in counts if v == variant} != set(range(5)):
            raise ValueError('Missing sampling seed')
    for seed in range(5):
        if len({frozenset(v) for (variant, s), v in initial.items() if s == seed}) != 1:
            raise ValueError('Unpaired initial sampled sets')
    with gzip.open(root/'inputs/zero-shot-oracle.csv.gz', 'rt') as handle:
        oracle_ids = [r['path_id'] for r in csv.DictReader(handle)]
    with gzip.open(root/'config/round-model-records.jsonl.gz', 'rt') as handle:
        model_keys = set()
        for line in handle:
            record = json.loads(line)
            key = identity(record)
            if key in model_keys or key not in {identity(p) for p in points if p['variant'] != 'intelligent'}:
                raise ValueError('Unexpected or duplicate per-round model configuration')
            model_keys.add(key)
            model = dict(record['model_record'])
            if 'cv_path_indices' in model:
                model['cv_path_ids'] = [[oracle_ids[i] for i in fold] for fold in model.pop('cv_path_indices')]
            if 'training_path_indices' in model:
                model['training_path_ids'] = [oracle_ids[i] for i in model.pop('training_path_indices')]
            digest = hashlib.sha256(json.dumps(model, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            if digest != record['decoded_model_record_sha256']:
                raise ValueError('Decoded per-round model configuration differs')
    if len(model_keys) != sum(p['variant'] != 'intelligent' for p in points):
        raise ValueError('Missing per-round model configuration')
    if (root/'data/checkpoints.csv').exists():
        figure_points = rows(root/'data/checkpoints.csv')
        observed = {identity(p): p for p in points}
        if len(figure_points) != len(points) or len({identity(p) for p in figure_points}) != len(points):
            raise ValueError('Figure checkpoint coverage differs')
        for point in figure_points:
            if any(point[k] != observed[identity(point)][k] for k in point):
                raise ValueError('Figure checkpoint differs from scientific observations')
    return {'status': 'verified', 'trajectories': len(counts), 'checkpoints': len(points),
            'prediction_values': int(prediction.size), 'gt_paths': len(gt),
            'maximum_metric_delta': maximum_metric_delta,
            'scope': 'Metrics, target precision, acquisition chronology, known CPU costs and figure checkpoint identity.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(json.dumps(verify(args.result_dir), indent=2))


if __name__ == '__main__':
    main()
