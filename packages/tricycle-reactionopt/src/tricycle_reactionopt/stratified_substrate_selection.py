"""Select classified stock substrates by capped square-root quotas and MaxMin."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import sqlite3
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .screening import _sha256
from .screening_rules import ScreeningRules
from .substrate_classes import CLASS_VERSION, SubstrateClassifier


@dataclass(frozen=True)
class StratifiedSelectionRequest:
    classification_dir: str
    output_dir: str
    ene_count: int = 2000
    diene_count: int = 5000
    minimum_per_class: int = 5
    random_seed: int = 42
    fingerprint_bits: int = 2048
    fingerprint_chirality: bool = True
    workers: int = 16
    batch_size: int = 2000

    def __post_init__(self) -> None:
        if not self.classification_dir or not self.output_dir:
            raise ValueError('classification_dir and output_dir are required')
        for name in ('ene_count', 'diene_count', 'fingerprint_bits', 'workers', 'batch_size'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('minimum_per_class', 'random_seed'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if type(self.fingerprint_chirality) is not bool:
            raise ValueError('fingerprint_chirality must be a boolean')
        if self.workers > 64 or self.batch_size > 10000:
            raise ValueError('workers must be <=64 and batch_size <=10000')


def allocate_quotas(counts: dict[str, int], target: int, minimum: int) -> dict[str, int]:
    """Cap quotas at inventory and use deterministic largest-remainder rounding.

    Each class first receives min(minimum, N). Remaining seats have fixed weights
    sqrt(N - base), with capacity saturation and redistribution before rounding.
    Lexicographic class IDs break exact remainder ties. Zero cells stay zero.
    """
    if type(target) is not int or target < 0 or type(minimum) is not int or minimum < 0:
        raise ValueError('target and minimum must be nonnegative integers')
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError('Inventory counts must be nonnegative integers')
    quotas = {key: min(minimum, counts[key]) for key in sorted(counts)}
    if not sum(quotas.values()) <= target <= sum(counts.values()):
        raise ValueError('Target must fit inventory and honor all class minimums')
    remaining = target - sum(quotas.values())
    capacity = {key: counts[key] - quotas[key] for key in quotas}
    weights = {key: math.sqrt(n) for key, n in capacity.items() if n}
    while remaining:
        weight_sum = sum(weights.values())
        shares = {key: remaining * weight / weight_sum for key, weight in weights.items()}
        saturated = [key for key, value in shares.items() if value >= capacity[key]]
        if saturated:
            for key in saturated:
                quotas[key] += capacity[key]
                remaining -= capacity[key]
                del weights[key]
            continue
        floors = {key: math.floor(value) for key, value in shares.items()}
        for key, value in floors.items():
            quotas[key] += value
        tail = remaining - sum(floors.values())
        order = sorted(shares, key=lambda key: (-(shares[key] - floors[key]), key))
        for key in order[:tail]:
            quotas[key] += 1
        remaining = 0
    if sum(quotas.values()) != target or any(quotas[k] > counts[k] for k in quotas):
        raise RuntimeError('Quota conservation failed')
    return quotas


def class_seed(seed: int, role: str, identifier: str) -> int:
    """Class seeds do not depend on process scheduling or other class sizes."""
    return int.from_bytes(hashlib.sha256(f'{seed}:{role}:{identifier}'.encode()).digest()[:4],
                          'big') & 0x7fffffff


def maxmin_indices(fingerprints: list, count: int, seed: int) -> list[int]:
    from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker

    if not 0 <= count <= len(fingerprints):
        raise ValueError('MaxMin count exceeds class inventory')
    if count == len(fingerprints):
        return list(range(count))
    if count == 0:
        return []
    chosen = list(MaxMinPicker().LazyBitVectorPick(fingerprints, len(fingerprints), count,
                                                  seed=seed))
    if len(chosen) != count or len(set(chosen)) != count:
        raise RuntimeError('MaxMin did not return the exact unique index count')
    return chosen


def _save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _readonly(database: Path) -> sqlite3.Connection:
    wal = Path(str(database) + '-wal')
    if wal.exists() and wal.stat().st_size:
        raise ValueError('Classification must be checkpointed before sampling')
    return sqlite3.connect(database.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)


def _pick_class(task: dict) -> dict:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    conn = _readonly(Path(task['database']))
    conn.row_factory = sqlite3.Row
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=task['bits'],
                                                          includeChirality=task['chirality'])
    fingerprints, identities = [], []
    try:
        cursor = conn.execute('SELECT isomeric_smiles FROM molecules WHERE class_id=? AND role=? '
                              'ORDER BY isomeric_smiles', (task['class_id'], task['role']))
        while batch := cursor.fetchmany(task['batch_size']):
            smiles = [row[0] for row in batch]
            molecules = [Chem.MolFromSmiles(value) for value in smiles]
            if any(mol is None for mol in molecules):
                raise ValueError('Classified stereoisomer failed parsing')
            # One fingerprint thread per class worker avoids nested oversubscription.
            fingerprints.extend(generator.GetFingerprints(molecules, numThreads=1))
            identities.extend(smiles)
        if len(identities) != task['available']:
            raise ValueError('Class inventory differs from the frozen count table')
        chosen = maxmin_indices(fingerprints, task['quota'], task['seed'])
        classifier = SubstrateClassifier(ScreeningRules.from_mapping(task['rules']))
        rows = []
        for rank, index in enumerate(chosen, 1):
            row = dict(conn.execute('SELECT * FROM molecules WHERE role=? AND isomeric_smiles=?',
                                    (task['role'], identities[index])).fetchone())
            actual = classifier.classify(row['canonical_smiles'], task['role'])
            if actual.class_id != task['class_id']:
                raise ValueError('Selected stock structure failed strict site/class revalidation')
            if not row['zinc_id'] or not row['source_file'] or row['source_line'] < 1:
                raise ValueError('Selected molecule has incomplete original stock provenance')
            row.pop('structure_id')
            row.pop('features_json')
            row = {'zinc_id': row.pop('zinc_id'), **row}
            nearest = '' if rank == 1 else 1.0 - max(DataStructs.BulkTanimotoSimilarity(
                fingerprints[index], [fingerprints[j] for j in chosen[:rank-1]]))
            row.update(class_available=task['available'], class_quota=task['quota'],
                       class_seed=task['seed'], pick_rank=rank,
                       minimum_distance_to_earlier_picks=nearest,
                       selection_mode='all_members' if len(chosen) == len(identities) else 'maxmin',
                       ene_site_count=int(task['role'] == 'ene'),
                       diene_site_count=int(task['role'] == 'diene'),
                       ecfp6_on_bits=json.dumps(list(fingerprints[index].GetOnBits()), separators=(',', ':')))
            rows.append(row)
        return {'role': task['role'], 'class_id': task['class_id'], 'rows': rows}
    finally:
        conn.close()


def select(request: StratifiedSelectionRequest) -> dict:
    from rdkit import rdBase

    from . import screening_rules, substrate_classes

    source, output = Path(request.classification_dir), Path(request.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Selection output must be empty')
    frozen = json.loads((source / 'classification.json').read_text())
    if frozen.get('status') != 'succeeded' or frozen.get('version') != CLASS_VERSION or not (
            frozen.get('conservation_verified') and frozen.get('source_pools_unchanged')):
        raise ValueError('A successful complete conserved classification is required')
    if rdBase.rdkitVersion != frozen['rdkit_version']:
        raise ValueError('RDKit must match the classified source protocol')
    predicates = [Path(screening_rules.__file__), Path(substrate_classes.__file__)]
    for path in predicates:
        if _sha256(path) != frozen['code_bindings'][str(path)]:
            raise ValueError('Screening/classification predicates differ from the frozen source')
    database = source / 'classified-substrates.sqlite'
    bindings = {str(source / 'classification.json'): _sha256(source / 'classification.json')}
    for name in ('classified-substrates.sqlite', 'class-counts.csv'):
        digest = _sha256(source / name)
        if digest != frozen['outputs'][name]['sha256']:
            raise ValueError(f'Frozen classification output changed: {name}')
        bindings[str(source / name)] = digest
    with (source / 'class-counts.csv').open(newline='') as stream:
        catalog = list(csv.DictReader(stream))
    if len(catalog) != frozen['theoretical_classes'] or len({r['class_id'] for r in catalog}) != len(catalog):
        raise ValueError('Incomplete or duplicate class catalog')
    quota_rows = []
    tasks = []
    rules = ScreeningRules.from_mapping(frozen['screening_rules'])
    with _readonly(database) as conn:
        actual_counts = dict(conn.execute('SELECT class_id,COUNT(*) FROM molecules GROUP BY class_id'))
    for role, target in [('ene', request.ene_count), ('diene', request.diene_count)]:
        counts = {r['class_id']: int(r['stereoisomers']) for r in catalog if r['role'] == role}
        if sum(counts.values()) != frozen['roles'][role]['classified_stereoisomers']:
            raise ValueError('Role inventory does not match classification metadata')
        if any(actual_counts.get(key, 0) != n for key, n in counts.items()):
            raise ValueError('Database and class count table disagree')
        quotas = allocate_quotas(counts, target, request.minimum_per_class)
        for key in sorted(counts):
            n, quota = counts[key], quotas[key]
            base = min(request.minimum_per_class, n)
            quota_rows.append({'role': role, 'class_id': key, 'available_stereoisomers': n,
                'base_quota': base, 'sqrt_weight': math.sqrt(n-base),
                'additional_quota': quota-base, 'quota': quota,
                'inventory_percent': 100*n/sum(counts.values()), 'sample_percent': 100*quota/target,
                'class_seed': class_seed(request.random_seed, role, key)})
            if quota:
                tasks.append({'database': str(database.resolve()), 'role': role, 'class_id': key,
                    'available': n, 'quota': quota, 'seed': class_seed(request.random_seed, role, key),
                    'bits': request.fingerprint_bits, 'chirality': request.fingerprint_chirality,
                    'batch_size': request.batch_size, 'rules': rules.to_dict()})
    output.mkdir(parents=True, exist_ok=True)
    _save(output / 'request.json', asdict(request))
    _csv(output / 'class-quotas.csv', quota_rows)
    code_bindings = {str(p): _sha256(p) for p in [Path(__file__), *predicates]}
    report = {'schema_version': 'stratified-substrate-selection-v1', 'status': 'running',
        'request': asdict(request), 'source_bindings': bindings, 'code_bindings': code_bindings,
        'classification_version': CLASS_VERSION, 'screening_rules': rules.to_dict(),
        'rdkit_version': rdBase.rdkitVersion, 'historical_prior_used': False,
        'identity': 'Distinct canonical isomeric graphs; no fingerprint or connectivity deduplication',
        'fingerprint': {'radius': 3, 'bits': request.fingerprint_bits,
                        'includeChirality': request.fingerprint_chirality},
        'quota_method': 'base=min(minimum,N); fixed sqrt(N-base) weights; capacity saturation; largest remainders; class ID ties',
        'selection_method': 'Class-local RDKit LazyBitVectorPick; Tanimoto distance; retain all when quota equals inventory',
        'candidate_order': 'Canonical isomeric SMILES lexicographic within class',
        'seed_method': 'First four SHA256 bytes of seed:role:class_id, big-endian, masked to 31 bits',
        'completed_classes': 0, 'roles': {}}
    _save(output / 'selection.json', report)
    selected = {'ene': [], 'diene': []}
    executor = None
    try:
        if request.workers > 1:
            executor = ProcessPoolExecutor(max_workers=request.workers,
                mp_context=multiprocessing.get_context('spawn'))
            results = executor.map(_pick_class, tasks, chunksize=1)
        else:
            results = map(_pick_class, tasks)
        class_output = output / 'classes'
        class_output.mkdir()
        for result in results:
            selected[result['role']].extend(result['rows'])
            _csv(class_output / (result['class_id'] + '.csv'), result['rows'])
            report['completed_classes'] += 1
            _save(output / 'selection.json', report)
            print(f"{report['completed_classes']}/{len(tasks)} {result['class_id']}: "
                  f"{len(result['rows'])} selected", flush=True)
        if executor:
            executor.shutdown()
            executor = None
        for role, target in [('ene', request.ene_count), ('diene', request.diene_count)]:
            rows = sorted(selected[role], key=lambda r: (r['class_id'], r['pick_rank']))
            if len(rows) != target or len({r['isomeric_smiles'] for r in rows}) != target:
                raise ValueError('Selected stereoisomer count is not exact and unique')
            _csv(output / f'selected-{role}.csv', rows)
            report['roles'][role] = {'eligible_stereoisomer_count': sum(
                r['available_stereoisomers'] for r in quota_rows if r['role'] == role),
                'selected': len(rows), 'selected_connectivity_count': len({r['connectivity_smiles'] for r in rows}),
                'occupied_classes': len({r['class_id'] for r in rows}),
                'missing_zinc_ids': sum(not r['zinc_id'] for r in rows),
                'selected_sha256': _sha256(output / f'selected-{role}.csv')}
        if {r['connectivity_smiles'] for r in selected['ene']} & {
                r['connectivity_smiles'] for r in selected['diene']}:
            raise ValueError('Selected role connectivity sets overlap')
        for path, digest in {**bindings, **code_bindings}.items():
            if _sha256(Path(path)) != digest:
                raise ValueError('Source data or selection code changed during execution')
        report.update(status='succeeded', selected_revalidated=True, source_unchanged=True,
                      role_connectivity_sets_disjoint=True, selection_frozen_before_historical_comparison=True)
        report['outputs'] = {str(p.relative_to(output)): {'sha256': _sha256(p), 'bytes': p.stat().st_size}
            for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'selection.json'}
        report['freeze_sha256'] = hashlib.sha256(json.dumps(report['outputs'], sort_keys=True).encode()).hexdigest()
        _save(output / 'selection.json', report)
        return report
    except BaseException as error:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        _save(output / 'selection.json', report)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    request = StratifiedSelectionRequest(**tomllib.loads(args.request.read_text()))
    if not args.live:
        print(json.dumps({'status': 'planned', 'source_accessed': False,
                          'request': asdict(request)}, indent=2))
        return
    print(json.dumps(select(request), indent=2))


if __name__ == '__main__':
    main()
