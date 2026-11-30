"""Select classified stock substrates by capped square-root quotas and MaxMin."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import re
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
    fixed_substrates_csv: str | None = None
    fixed_substrates_sha256: str | None = None
    excluded_substrates_csv: str | None = None
    excluded_substrates_sha256: str | None = None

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
        if (self.fixed_substrates_csv is None) != (self.fixed_substrates_sha256 is None):
            raise ValueError('Fixed substrates require both CSV and SHA256')
        if self.fixed_substrates_csv is not None and (
                not isinstance(self.fixed_substrates_csv, str) or not self.fixed_substrates_csv
                or not isinstance(self.fixed_substrates_sha256, str)
                or not re.fullmatch(r'[a-f0-9]{64}', self.fixed_substrates_sha256)):
            raise ValueError('Invalid fixed substrate CSV/SHA256 binding')
        if (self.excluded_substrates_csv is None) != (self.excluded_substrates_sha256 is None):
            raise ValueError('Excluded substrates require both CSV and SHA256')
        if self.excluded_substrates_csv is not None and (
                not isinstance(self.excluded_substrates_csv, str) or not self.excluded_substrates_csv
                or not isinstance(self.excluded_substrates_sha256, str)
                or not re.fullmatch(r'[a-f0-9]{64}', self.excluded_substrates_sha256)):
            raise ValueError('Invalid excluded substrate CSV/SHA256 binding')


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


def _fixed_rows(request: StratifiedSelectionRequest, frozen: dict) -> dict[str, list[dict]]:
    """Validate explicit fixed identities and named admission exceptions."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    from .substrate_selection import connectivity, stereoisomer_identity

    result: dict[str, list[dict]] = {'ene': [], 'diene': []}
    if request.fixed_substrates_csv is None:
        return result
    path = Path(request.fixed_substrates_csv)
    if _sha256(path) != request.fixed_substrates_sha256:
        raise ValueError('Fixed substrate CSV checksum mismatch')
    classifier = SubstrateClassifier(ScreeningRules.from_mapping(frozen['screening_rules']))
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=request.fingerprint_bits,
                                                          includeChirality=request.fingerprint_chirality)
    seen, identifiers = set(), set()
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != {'role', 'substrate_id', 'smiles', 'screening_reason'}:
            raise ValueError('Fixed CSV requires role, substrate_id, smiles, screening_reason')
        for line, item in enumerate(reader, 2):
            role = item['role']
            if role not in result or not item['substrate_id']:
                raise ValueError('Invalid fixed substrate role/identifier')
            identity = stereoisomer_identity(item['smiles'])
            if (role, identity) in seen or (role, item['substrate_id']) in identifiers:
                raise ValueError('Duplicate fixed substrate identity or identifier')
            seen.add((role, identity))
            identifiers.add((role, item['substrate_id']))
            reason = getattr(classifier.screener.evaluate(identity), role + '_reason')
            if reason != item['screening_reason']:
                raise ValueError('Fixed substrate admission reason differs from its explicit binding')
            features = classifier.classify(identity, role)
            molecule = Chem.MolFromSmiles(identity)
            cap = frozen.get('post_screening_size_filter', {}).get(role + '_max_heavy_atoms')
            if cap is not None and molecule.GetNumHeavyAtoms() > cap:
                raise ValueError('Fixed substrate exceeds the role heavy-atom cap')
            fp = generator.GetFingerprint(molecule)
            result[role].append(dict(zinc_id='', role=role, isomeric_smiles=identity,
                connectivity_smiles=connectivity(identity), canonical_smiles=item['smiles'],
                source_file=str(path.resolve()), source_line=line, source_rows=1,
                class_id=features.class_id, class_available=0, class_quota=0,
                heavy_atom_count=molecule.GetNumHeavyAtoms(),
                class_seed=class_seed(request.random_seed, role, features.class_id), pick_rank=0,
                minimum_distance_to_earlier_picks='', selection_mode='fixed',
                ene_site_count=int(role == 'ene'), diene_site_count=int(role == 'diene'),
                ecfp6_on_bits=json.dumps(list(fp.GetOnBits()), separators=(',', ':')),
                fixed_substrate_id=item['substrate_id'], screening_reason=reason))
    if not seen:
        raise ValueError('Fixed substrate CSV is empty')
    for role, target in [('ene', request.ene_count), ('diene', request.diene_count)]:
        if len(result[role]) > target:
            raise ValueError('Fixed substrate count exceeds total role budget')
    return result


def _excluded_rows(request: StratifiedSelectionRequest) -> dict[str, set[str]]:
    """Load checksum-bound role identities that must be absent from the sample."""
    from .substrate_selection import stereoisomer_identity

    result: dict[str, set[str]] = {'ene': set(), 'diene': set()}
    if request.excluded_substrates_csv is None:
        return result
    path = Path(request.excluded_substrates_csv)
    if _sha256(path) != request.excluded_substrates_sha256:
        raise ValueError('Excluded substrate CSV checksum mismatch')
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'role', 'isomeric_smiles', 'reason'} <= set(reader.fieldnames or []):
            raise ValueError('Excluded CSV requires role, isomeric_smiles, reason')
        for row in reader:
            role = row['role']
            if role not in result or not row['reason']:
                raise ValueError('Invalid excluded substrate role/reason')
            identity = stereoisomer_identity(row['isomeric_smiles'])
            if identity in result[role]:
                raise ValueError('Duplicate excluded substrate identity')
            result[role].add(identity)
    return result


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
            excluded = set(task.get('excluded_identities', []))
            smiles = [row[0] for row in batch if row[0] not in excluded]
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
            if task.get('fixed_mode'):
                row.update(fixed_substrate_id='', screening_reason='accepted',
                           heavy_atom_count=Chem.MolFromSmiles(row['isomeric_smiles']).GetNumHeavyAtoms())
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
    fixed = _fixed_rows(request, frozen)
    omitted = _excluded_rows(request)
    if request.fixed_substrates_csv:
        bindings[str(Path(request.fixed_substrates_csv))] = request.fixed_substrates_sha256
    if request.excluded_substrates_csv:
        bindings[str(Path(request.excluded_substrates_csv))] = request.excluded_substrates_sha256
    for role, rows in fixed.items():
        if any(row['isomeric_smiles'] in omitted[role] for row in rows):
            raise ValueError('A fixed substrate is also excluded')
    with _readonly(database) as conn:
        actual_counts = dict(conn.execute('SELECT class_id,COUNT(*) FROM molecules GROUP BY class_id'))
        excluded = {'ene': {}, 'diene': {}}
        for role, rows in fixed.items():
            for row in rows:
                found = conn.execute('SELECT class_id FROM molecules WHERE role=? AND isomeric_smiles=?',
                                     (role, row['isomeric_smiles'])).fetchone()
                if found:
                    if found[0] != row['class_id']:
                        raise ValueError('Fixed substrate class disagrees with pool')
                    excluded[role].setdefault(found[0], []).append(row['isomeric_smiles'])
        for role, identities in omitted.items():
            for identity in sorted(identities):
                found = conn.execute('SELECT class_id FROM molecules WHERE role=? AND isomeric_smiles=?',
                                     (role, identity)).fetchone()
                if found:
                    excluded[role].setdefault(found[0], []).append(identity)
    for role, target in [('ene', request.ene_count), ('diene', request.diene_count)]:
        counts = {r['class_id']: int(r['stereoisomers']) for r in catalog if r['role'] == role}
        if sum(counts.values()) != frozen['roles'][role]['classified_stereoisomers']:
            raise ValueError('Role inventory does not match classification metadata')
        if any(actual_counts.get(key, 0) != n for key, n in counts.items()):
            raise ValueError('Database and class count table disagree')
        original_counts = dict(counts)
        counts = {key: n-len(excluded[role].get(key, [])) for key, n in counts.items()}
        quotas = allocate_quotas(counts, target-len(fixed[role]), request.minimum_per_class)
        for key in sorted(counts):
            n, quota = counts[key], quotas[key]
            base = min(request.minimum_per_class, n)
            quota_rows.append({'role': role, 'class_id': key, 'available_stereoisomers': n,
                'base_quota': base, 'sqrt_weight': math.sqrt(n-base),
                'additional_quota': quota-base, 'quota': quota,
                'inventory_percent': 100*n/sum(counts.values()), 'sample_percent': 100*quota/target,
                'class_seed': class_seed(request.random_seed, role, key)})
            if request.fixed_substrates_csv:
                fixed_count = sum(row['class_id'] == key for row in fixed[role])
                quota_rows[-1].update(original_pool_stereoisomers=original_counts[key],
                    excluded_fixed_stereoisomers=original_counts[key]-n,
                    fixed_quota=fixed_count, total_quota=quota+fixed_count)
            if quota:
                tasks.append({'database': str(database.resolve()), 'role': role, 'class_id': key,
                    'available': n, 'quota': quota, 'seed': class_seed(request.random_seed, role, key),
                    'bits': request.fingerprint_bits, 'chirality': request.fingerprint_chirality,
                    'batch_size': request.batch_size, 'rules': rules.to_dict(),
                    'excluded_identities': excluded[role].get(key, []),
                    'fixed_mode': bool(request.fixed_substrates_csv)})
    output.mkdir(parents=True, exist_ok=True)
    _save(output / 'request.json', asdict(request))
    _csv(output / 'class-quotas.csv', quota_rows)
    code_bindings = {str(p): _sha256(p) for p in [Path(__file__), *predicates]}
    report = {'schema_version': 'stratified-substrate-selection-v1', 'status': 'running',
        'request': asdict(request), 'source_bindings': bindings, 'code_bindings': code_bindings,
        'classification_version': CLASS_VERSION, 'screening_rules': rules.to_dict(),
        'rdkit_version': rdBase.rdkitVersion, 'historical_prior_used': bool(request.fixed_substrates_csv),
        'identity': 'Distinct canonical isomeric graphs; no fingerprint or connectivity deduplication',
        'fingerprint': {'radius': 3, 'bits': request.fingerprint_bits,
                        'includeChirality': request.fingerprint_chirality},
        'quota_method': 'base=min(minimum,N); fixed sqrt(N-base) weights; capacity saturation; largest remainders; class ID ties',
        'selection_method': 'Class-local RDKit LazyBitVectorPick; Tanimoto distance; retain all when quota equals inventory',
        'candidate_order': 'Canonical isomeric SMILES lexicographic within class',
        'seed_method': 'First four SHA256 bytes of seed:role:class_id, big-endian, masked to 31 bits',
        'completed_classes': 0, 'roles': {}}
    if request.fixed_substrates_csv:
        report['fixed_substrates'] = {
            'counts': {role: len(rows) for role, rows in fixed.items()},
            'policy': 'Fixed identities consume the total role budget; exclude exact fixed graphs from stock before residual class quotas and independent MaxMin. Fixed rows do not seed MaxMin.',
            'exceptions': [dict(role=role, substrate_id=row['fixed_substrate_id'],
                                isomeric_smiles=row['isomeric_smiles'], reason=row['screening_reason'])
                           for role, rows in fixed.items() for row in rows
                           if row['screening_reason'] != 'accepted']}
        report['revalidation_scope'] = 'Stock picks obey current admission; fixed rows obey their checksum-bound named admission reasons, role sites and size caps.'
    if request.excluded_substrates_csv:
        report['excluded_substrates'] = {
            'counts': {role: len(rows) for role, rows in omitted.items()},
            'policy': 'Exclude checksum-bound exact role stereoisomers before class quotas and MaxMin.'}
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
            if fixed[role]:
                _csv(output / f'fixed-{role}.csv', fixed[role])
            selected[role].extend(fixed[role])
            rows = sorted(selected[role], key=lambda r: (r['class_id'], r['pick_rank'], r['isomeric_smiles']))
            if len(rows) != target or len({r['isomeric_smiles'] for r in rows}) != target:
                raise ValueError('Selected stereoisomer count is not exact and unique')
            _csv(output / f'selected-{role}.csv', rows)
            report['roles'][role] = {'eligible_stereoisomer_count': sum(
                r['available_stereoisomers'] for r in quota_rows if r['role'] == role),
                'selected': len(rows), 'selected_connectivity_count': len({r['connectivity_smiles'] for r in rows}),
                'occupied_classes': len({r['class_id'] for r in rows}),
                'missing_zinc_ids': sum(not r['zinc_id'] for r in rows),
                'selected_sha256': _sha256(output / f'selected-{role}.csv')}
            if request.fixed_substrates_csv:
                report['roles'][role].update(fixed_selected=len(fixed[role]),
                    sampled_selected=target-len(fixed[role]),
                    stock_missing_zinc_ids=sum(not r['zinc_id'] for r in rows if r['selection_mode'] != 'fixed'))
        if {r['connectivity_smiles'] for r in selected['ene']} & {
                r['connectivity_smiles'] for r in selected['diene']}:
            raise ValueError('Selected role connectivity sets overlap')
        for path, digest in {**bindings, **code_bindings}.items():
            if _sha256(Path(path)) != digest:
                raise ValueError('Source data or selection code changed during execution')
        report.update(status='succeeded', selected_revalidated=True, source_unchanged=True,
                      role_connectivity_sets_disjoint=True,
                      selection_frozen_before_historical_comparison=not bool(request.fixed_substrates_csv))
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
