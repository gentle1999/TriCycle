"""Matched-model regression trajectories with isolated oracle and evaluation records."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import io
import json
import math
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from tricycle_core.metrics import regression_metrics
from tricycle_core.record_ledger import RecordLedger
from tricycle_core.toml import load_toml

from .protocols import REGRESSION_MODELS
from .regression_round import (
    RegressionRoundRequest,
    execute_round,
    plan_round,
    sar_data,
    sar_models,
)


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows: list[dict], fields: list[str]) -> bytes:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def pair(row: dict) -> str:
    return json.dumps([row['ene_id'], row['diene_id']], separators=(',', ':'))


def native_bytes(rows: Any, *, labels: bool) -> bytes:
    fields = ['path_id', 'ene_id', 'diene_id', 'rxn_smiles', 'G_T_activate']
    return csv_bytes([{**{k: getattr(r, k) for k in fields[:-1]},
                       'G_T_activate': r.target if labels else ''} for r in rows], fields)


@dataclass(frozen=True)
class RegressionTrajectoryRequest:
    round_request: str
    oracle_csv: str
    evaluation_csv: str
    costs_csv: str
    cost_provenance: str
    evaluation_points: int = 3
    replay_mode: str = 'closed-pool'
    candidates_csv: str = ''
    initial_pairs_csv: str = ''
    sampling_seed: int | None = None

    def __post_init__(self) -> None:
        if type(self.evaluation_points) is not int or self.evaluation_points < 2:
            raise ValueError('Trajectory requires at least two evaluation points')
        if not self.cost_provenance.strip():
            raise ValueError('Explicit cost provenance is required')
        if self.replay_mode not in {'closed-pool', 'historical-label-replay'}:
            raise ValueError('Unknown regression replay mode')
        if self.replay_mode == 'historical-label-replay':
            if not self.candidates_csv or not self.initial_pairs_csv:
                raise ValueError('Historical replay requires prior candidates and attempted initial pairs')
        elif self.candidates_csv or self.initial_pairs_csv:
            raise ValueError('Separate candidates and initial pairs require historical replay')
        if self.sampling_seed is not None and (
            type(self.sampling_seed) is not int or not 0 <= self.sampling_seed < 2 ** 32
        ):
            raise ValueError('sampling_seed must be an unsigned 32-bit integer')

    @classmethod
    def from_toml(cls, path: Path) -> RegressionTrajectoryRequest:
        data = load_toml(path)
        for key in ('round_request', 'oracle_csv', 'evaluation_csv', 'costs_csv',
                    'candidates_csv', 'initial_pairs_csv'):
            if data.get(key):
                data[key] = str((path.parent / data[key]).resolve())
        return cls(**data)


def initial_pairs(request: RegressionTrajectoryRequest, initial: Any) -> set[str]:
    if not request.initial_pairs_csv:
        return {r.pair_id for r in initial}
    rows = read_csv(Path(request.initial_pairs_csv))
    ids = [pair(r) for r in rows]
    if not ids or len(set(ids)) != len(ids) or any(
        not r['ene_id'] or not r['diene_id'] for r in rows
    ):
        raise ValueError('Initial attempted pairs must be nonempty and unique')
    return set(ids)


def inputs(request: RegressionTrajectoryRequest) -> tuple[Any, ...]:
    base = RegressionRoundRequest.from_toml(Path(request.round_request))
    initial = sar_data.read_rows(Path(base.revealed_csv), Path(base.substrates_csv), labeled=True)
    pool = sar_data.read_rows(Path(base.pool_csv), Path(base.substrates_csv), labeled=False, allow_empty=True)
    oracle = sar_data.read_rows(Path(request.oracle_csv), Path(base.substrates_csv), labeled=True)
    evaluation = sar_data.read_rows(Path(request.evaluation_csv), Path(base.substrates_csv), labeled=True)
    def identities(rows: Any) -> dict:
        return {r.path_id: (r.ene_id, r.diene_id, r.rxn_smiles) for r in rows}
    attempted = initial_pairs(request, initial)
    if request.replay_mode == 'historical-label-replay':
        candidates = sar_data.read_rows(Path(request.candidates_csv), Path(base.substrates_csv), labeled=False)
        universe = {r.pair_id for r in candidates}
        if not attempted <= universe or not {r.pair_id for r in oracle} <= universe:
            raise ValueError('Initial or oracle pairs fall outside the prior candidate space')
        if {r.pair_id for r in evaluation} != universe:
            raise ValueError('Independent evaluation must cover the complete pair space')
        if identities(pool) != identities([r for r in candidates if r.pair_id not in attempted]):
            raise ValueError('Pool must contain every unattempted prior path, including failed oracle pairs')
        if identities(initial) != identities([r for r in oracle if r.pair_id in attempted]):
            raise ValueError('Initial training must contain all and only available initial oracle paths')
    else:
        candidates = tuple(replace(r, target=None) for r in oracle)
        universe = {r.pair_id for r in oracle}
        if identities((*initial, *pool)) != identities(oracle) or identities(evaluation) != identities(oracle):
            raise ValueError('Oracle and fixed full-space evaluation must match the native reaction universe')
    truth = {r.path_id: r.target for r in oracle}
    if any(r.path_id not in truth or r.target != truth[r.path_id] for r in initial):
        raise ValueError('Initial labels differ from the oracle')
    costs: dict[str, float] = {}
    for row in read_csv(Path(request.costs_csv)):
        key = pair(row)
        cost = float(row['core_hours'])
        if key in costs or not math.isfinite(cost) or cost < 0:
            raise ValueError('Costs must be unique, finite and nonnegative')
        costs[key] = cost
    if set(costs) != universe:
        raise ValueError('Complete pair cost coverage is required; missing costs are not zero')
    return base, initial, pool, oracle, evaluation, costs, candidates


def plan_trajectory(request: RegressionTrajectoryRequest) -> dict:
    base, initial, _, oracle, evaluation, costs, candidates = inputs(request)
    base_plan = plan_round(base)
    if base.budget < 1:
        raise ValueError('Trajectory acquisition budget must be positive')
    paths = [request.round_request, request.oracle_csv, request.evaluation_csv, request.costs_csv]
    paths.extend(p for p in (request.candidates_csv, request.initial_pairs_csv) if p)
    return {
        'schema': 'tricycle.regression-trajectory/v1', 'request': asdict(request),
        'round_plan': base_plan, 'inputs': {p: digest(Path(p)) for p in paths},
        'trajectory_source_sha256': digest(Path(__file__)),
        'initial_pair_ids': sorted(initial_pairs(request, initial)),
        'universe_paths': len(oracle), 'evaluation_paths': len(evaluation),
        'candidate_paths': len(candidates), 'candidate_pairs': len(costs),
        'oracle_pairs': len({r.pair_id for r in oracle}),
        'sampling_seed': base.seed if request.sampling_seed is None else request.sampling_seed,
        'model_seed': base.seed,
        'evaluation_scope': 'fixed full candidate space; increasing structural training overlap; evaluation-only labels',
        'cost_policy': 'unique attempted pairs including initialization and failures; SAR runtime excluded',
        'timing': 'evaluate fitted model at current revealed cost, then acquire for next checkpoint',
        'update_policy': 'refit from configured initialization on cumulative true oracle labels',
    }


def run_trajectory(request: RegressionTrajectoryRequest, output: Path) -> dict:
    plan = plan_trajectory(request)
    base, initial, _, oracle, evaluation, costs, candidates = inputs(request)
    if output.exists():
        raise ValueError('Trajectory output must be new')
    output.mkdir(parents=True)
    (output / 'run.json').write_bytes(json_bytes({**plan, 'status': 'running'}))
    revealed = initial_pairs(request, initial)
    live = tempfile.TemporaryDirectory(prefix='regression-trajectory-ledger-')
    ledger = RecordLedger.create(Path(live.name) / 'records.sqlite')

    def snapshot() -> None:
        temporary = output / 'records.sqlite.tmp'
        ledger.backup(temporary)
        temporary.replace(output / 'records.sqlite')
    with ledger.transaction():
        ledger.put('trajectory.json', json_bytes(plan), exclusive=True)
        ledger.mkdir('inputs')
        ledger.put('inputs/oracle.csv', Path(request.oracle_csv).read_bytes(), exclusive=True)
        ledger.put('inputs/evaluation.csv', Path(request.evaluation_csv).read_bytes(), exclusive=True)
        ledger.put('inputs/costs.csv', Path(request.costs_csv).read_bytes(), exclusive=True)
        for name in ('candidates', 'initial_pairs'):
            source = getattr(request, name + '_csv')
            if source:
                ledger.put(f'inputs/{name}.csv', Path(source).read_bytes(), exclusive=True)
        ledger.put('state.json', json_bytes({'status': 'running', 'next_round': 0}))
    checkpoints: list[dict] = []
    failure: Exception | None = None
    try:
        for index in range(request.evaluation_points):
            remaining = [r for r in candidates if r.pair_id not in revealed]
            train = [r for r in oracle if r.pair_id in revealed]
            # The final checkpoint is evaluation-only. No future oracle label or
            # actual cost enters the model/acquisition request.
            budget = min(base.budget, len({r.pair_id for r in remaining}))
            if index == request.evaluation_points - 1:
                budget = 0
            with tempfile.TemporaryDirectory(prefix='regression-trajectory-round-') as temporary:
                work = Path(temporary)
                (work / 'revealed.csv').write_bytes(native_bytes(train, labels=True))
                (work / 'pool.csv').write_bytes(native_bytes(remaining, labels=False))
                round_request = replace(base, revealed_csv=str(work / 'revealed.csv'),
                                        pool_csv=str(work / 'pool.csv'), budget=budget)
                start = time.monotonic()
                execute_round(round_request, work / 'raw',
                              evaluation_rows=[replace(r, target=None) for r in evaluation])
                seconds = time.monotonic() - start
                # Use exactly the same compact collector as single-round Bohr jobs.
                namespace = sar_models.__name__.rsplit('.', 1)[0]
                collector = importlib.import_module(namespace + '.literature_outputs')
                model_name = REGRESSION_MODELS[base.strategy]
                collector.collect_round(work, {'round_output': 'raw', 'model': model_name, 'fold': 0}, work / 'compact', 0)
                selection = json.loads((work / 'compact/selection.json').read_text())
                predictions = read_csv(work / 'raw/evaluation-predictions.csv')
                lookup = {r['path_id']: float(r['prediction']) for r in predictions}
                if len(lookup) != len(evaluation) or set(lookup) != {r.path_id for r in evaluation}:
                    raise ValueError('Evaluation prediction coverage differs')
                metrics = regression_metrics([float(r.target) for r in evaluation],
                                             [lookup[r.path_id] for r in evaluation])
                new = selection['selected_pair_ids']
                if set(new) & revealed or not set(new) <= set(costs):
                    raise ValueError('Duplicate or unknown acquired pair')
                point = {
                    'variant': base.strategy, 'seed': plan['sampling_seed'], 'round_index': index,
                    'sampled_pairs': len(revealed), 'sampled_paths': len(train),
                    'cost': math.fsum(costs[k] for k in sorted(revealed)),
                    'mae': metrics['mae'], 'rmse': metrics['rmse'], 'bias': metrics['bias'],
                    'n_gt': metrics['n'], 'sar_seconds': seconds,
                }
                if request.replay_mode == 'historical-label-replay':
                    point['labeled_pairs'] = len({r.pair_id for r in train})
                    point['failed_pairs'] = len(revealed) - point['labeled_pairs']
                key = f'round-{index:04d}'
                with ledger.transaction():
                    ledger.mkdir(key)
                    for name in ('run.json', 'predictions.csv', 'selection.json', 'status.csv'):
                        ledger.put(f'{key}/{name}', (work / 'compact' / name).read_bytes(), exclusive=True)
                    ledger.put(f'{key}/evaluation-predictions.csv', (work / 'raw/evaluation-predictions.csv').read_bytes(), exclusive=True)
                    ledger.put(f'{key}/revealed.csv', (work / 'revealed.csv').read_bytes(), exclusive=True)
                    ledger.put(f'{key}/pool.csv', (work / 'pool.csv').read_bytes(), exclusive=True)
                    ledger.put(f'{key}/checkpoint.json', json_bytes(point), exclusive=True)
                    ledger.put('state.json', json_bytes({'status': 'running', 'next_round': index + 1}))
                snapshot()
                checkpoints.append(point)
                print(json.dumps({'round': index, 'strategy': base.strategy, **point, 'new_pairs': len(new)}), flush=True)
                revealed.update(new)
                if index < request.evaluation_points - 1 and not new:
                    # Permit a final fitted checkpoint after exhaustion, but do
                    # not fabricate repeated points when a whole KB block cannot fit.
                    if remaining:
                        raise ValueError('Acquisition made no progress within the whole-block budget')
                    break
    except Exception as exc:
        failure = exc
    with ledger.transaction():
        ledger.put('state.json', json_bytes({'status': 'failed' if failure else 'completed',
                   'completed_checkpoints': len(checkpoints), 'error': str(failure) if failure else ''}))
    ledger.verify()
    snapshot()
    live.cleanup()
    if checkpoints:
        (output / 'checkpoints.csv').write_bytes(csv_bytes(checkpoints, list(checkpoints[0])))
    result = {**plan, 'status': 'failed' if failure else 'completed',
              'completed_checkpoints': len(checkpoints),
              'output_sha256': {p.name: digest(p) for p in output.iterdir() if p.name != 'run.json'}}
    if failure:
        result['error'] = f'{type(failure).__name__}: {failure}'
    (output / 'run.json').write_bytes(json_bytes(result))
    if failure:
        raise failure
    verify_trajectory(output)
    return result


def verify_trajectory(output: Path) -> dict:
    """Recompute costs/errors and validate label chronology from the closed ledger."""
    record = json.loads((output / 'run.json').read_text())
    for name, value in record['output_sha256'].items():
        if Path(name).name != name or digest(output / name) != value:
            raise ValueError('Trajectory output hash mismatch')
    ledger = RecordLedger(output / 'records.sqlite')
    ledger.verify()
    def rows(key: str) -> list[dict]:
        return list(csv.DictReader(io.StringIO(ledger.read(key).decode())))
    plan = json.loads(ledger.read('trajectory.json'))
    input_names = ['oracle', 'evaluation', 'costs']
    input_names.extend(name for name in ('candidates', 'initial_pairs')
                       if plan['request'].get(name + '_csv'))
    for name in input_names:
        path = plan['request'][name + '_csv']
        if hashlib.sha256(ledger.read(f'inputs/{name}.csv')).hexdigest() != plan['inputs'][path]:
            raise ValueError('Trajectory input differs from its planned hash')
    truth = rows('inputs/evaluation.csv')
    oracle = {r['path_id']: r for r in rows('inputs/oracle.csv')}
    truth_by_id = {r['path_id']: r for r in truth}
    candidates = ({r['path_id']: r for r in rows('inputs/candidates.csv')}
                  if 'candidates' in input_names else oracle)
    costs = {pair(r): float(r['core_hours']) for r in rows('inputs/costs.csv')}
    acquired = set(plan['initial_pair_ids'])
    if 'initial_pairs' in input_names and acquired != {pair(r) for r in rows('inputs/initial_pairs.csv')}:
        raise ValueError('Initial attempted pairs differ from the frozen input')
    points = read_csv(output / 'checkpoints.csv')
    for index, point in enumerate(points):
        key = f'round-{index:04d}'
        stored = json.loads(ledger.read(f'{key}/checkpoint.json'))
        if point != {k: str(v) for k, v in stored.items()} or int(point['round_index']) != index:
            raise ValueError('Trajectory checkpoints differ from ledger')
        round_record = json.loads(ledger.read(f'{key}/run.json'))
        if round_record['status'] != 'completed':
            raise ValueError('Trajectory contains an incomplete model round')
        for name, value in round_record['output_sha256'].items():
            if hashlib.sha256(ledger.read(f'{key}/{name}')).hexdigest() != value:
                raise ValueError('Round output differs from its manifest')
        for name in ('revealed', 'pool'):
            path = round_record['request'][name + '_csv']
            if hashlib.sha256(ledger.read(f'{key}/{name}.csv')).hexdigest() != round_record['inputs'][path]:
                raise ValueError('Round partition differs from the actual model input')
        training = rows(f'{key}/revealed.csv')
        pool = rows(f'{key}/pool.csv')
        expected = {p for p, r in oracle.items() if pair(r) in acquired}
        if len(training) != len(expected) or {r['path_id'] for r in training} != expected or any(
            any(r[k] != oracle[r['path_id']][k] for k in ('path_id', 'ene_id', 'diene_id', 'rxn_smiles'))
            or float(r['G_T_activate']) != float(oracle[r['path_id']]['G_T_activate']) for r in training
        ):
            raise ValueError('Training does not contain exactly the cumulative revealed oracle labels')
        expected_pool = {p for p, r in candidates.items() if pair(r) not in acquired}
        if (len(pool) != len(expected_pool)
                or {r['path_id'] for r in pool} != expected_pool or any(r['G_T_activate'] for r in pool)
                or any(any(r[k] != candidates[r['path_id']][k] for k in ('ene_id', 'diene_id', 'rxn_smiles')) for r in pool)):
            raise ValueError('Candidate labels leaked or pool coverage differs')
        predictions = rows(f'{key}/evaluation-predictions.csv')
        lookup = {r['path_id']: float(r['prediction']) for r in predictions}
        if (len(predictions) != len(truth) or len(lookup) != len(truth)
                or set(lookup) != {r['path_id'] for r in truth}
                or any(any(r[k] != truth_by_id[r['path_id']][k] for k in ('ene_id', 'diene_id')) for r in predictions)):
            raise ValueError('Evaluation identity mismatch')
        measured = regression_metrics([float(r['G_T_activate']) for r in truth], [lookup[r['path_id']] for r in truth])
        if int(point['n_gt']) != measured['n']:
            raise ValueError('Evaluation count differs')
        for field in ('mae', 'rmse', 'bias'):
            if not math.isclose(float(point[field]), measured[field], rel_tol=0, abs_tol=1e-12):
                raise ValueError('Trajectory metric differs from actual predictions')
        if (int(point['sampled_pairs']) != len(acquired) or int(point['sampled_paths']) != len(training)
                or not math.isclose(float(point['cost']), math.fsum(costs[k] for k in sorted(acquired)), abs_tol=1e-12)):
            raise ValueError('Trajectory cost is not aligned to current training labels')
        if 'initial_pairs' in input_names:
            labeled = len({pair(r) for r in training})
            if int(point['labeled_pairs']) != labeled or int(point['failed_pairs']) != len(acquired) - labeled:
                raise ValueError('Attempted and successfully labeled pair counts differ')
        if (int(point['seed']) != plan.get('sampling_seed', plan['round_plan']['request']['seed'])
                or round_record['request']['seed'] != plan['round_plan']['request']['seed']):
            raise ValueError('Sampling or model seed differs from the frozen protocol')
        selection = json.loads(ledger.read(f'{key}/selection.json'))
        new = selection['selected_pair_ids']
        if len(new) != len(set(new)) or set(new) & acquired or not set(new) <= set(costs):
            raise ValueError('Invalid trajectory acquisition')
        if set(selection['selected_path_ids']) != {p for p, r in candidates.items() if pair(r) in new}:
            raise ValueError('Selected pair/path expansion differs')
        if index == len(points) - 1 and new:
            raise ValueError('Final checkpoint has an acquisition without subsequent refit')
        acquired.update(new)
    if len(points) != record['completed_checkpoints'] or record['status'] != 'completed':
        raise ValueError('Incomplete trajectory')
    return {'status': 'verified', 'checkpoints': len(points), 'strategy': plan['round_plan']['request']['strategy']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'run', 'verify'))
    parser.add_argument('--request', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'verify':
        result = verify_trajectory(args.out_dir)
    else:
        if args.request is None:
            parser.error('--request is required')
        request = RegressionTrajectoryRequest.from_toml(args.request.resolve())
        result = plan_trajectory(request) if args.action == 'plan' else run_trajectory(request, args.out_dir)
        if args.action == 'run':
            result = {k: result[k] for k in ('status', 'completed_checkpoints')}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
