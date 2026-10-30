"""Annotate complete frozen stereoisomer pools with site-bound structural classes."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import multiprocessing
import sqlite3
import tomllib
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .screening import _sha256
from .screening_rules import ScreeningRules
from .substrate_classes import (
    CLASS_VERSION,
    FAMILY_SMARTS,
    LOCAL_SMARTS,
    SubstrateClassifier,
    class_catalog,
)


@dataclass(frozen=True)
class ClassificationRequest:
    pool_dir: str = ''
    output_dir: str = ''
    workers: int = 16
    batch_size: int = 2000
    screening_dir: str = ''

    def __post_init__(self) -> None:
        if not self.output_dir or bool(self.pool_dir) == bool(self.screening_dir):
            raise ValueError('output_dir and exactly one of pool_dir or screening_dir are required')
        if type(self.workers) is not int or not 1 <= self.workers <= 64:
            raise ValueError('workers must be an integer from 1 to 64')
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 10000:
            raise ValueError('batch_size must be an integer from 1 to 10000')


def _save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + '\n')


_CLASSIFIER: SubstrateClassifier | None = None


def _initialize(rules: dict) -> None:
    global _CLASSIFIER
    _CLASSIFIER = SubstrateClassifier(ScreeningRules.from_mapping(rules))


def _batch(role: str, rows: list[dict]) -> list[dict]:
    if _CLASSIFIER is None:
        raise RuntimeError('Classification worker was not initialized')
    results = []
    for row in rows:
        features = _CLASSIFIER.classify(row['isomeric_smiles'], role).to_dict()
        results.append({**row, **features})
    return results


def _input_batches(conn: sqlite3.Connection, size: int):
    conn.row_factory = sqlite3.Row
    cursor = conn.execute('SELECT * FROM molecules ORDER BY isomeric_smiles')
    while rows := cursor.fetchmany(size):
        yield [dict(row) for row in rows]


def _ordered_results(executor: ProcessPoolExecutor | None, role: str, batches, workers: int):
    if executor is None:
        for batch in batches:
            yield _batch(role, batch)
        return
    # Keep both task buffers and completed results bounded, preserving input order.
    pending = deque()
    for batch in batches:
        pending.append(executor.submit(_batch, role, batch))
        if len(pending) >= 2 * workers:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def classify(request: ClassificationRequest) -> dict:
    from rdkit import rdBase

    source, output = Path(request.pool_dir), Path(request.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Classification output must be empty')
    frozen = None
    if request.pool_dir:
        frozen = json.loads((source / 'selection.json').read_text())
        if frozen['status'] != 'succeeded' or not frozen['selection_frozen_before_historical_comparison']:
            raise ValueError('Complete frozen source pools are required')
        if frozen.get('schema_version') != 'substrate-selection-v2':
            raise ValueError('Source pools must preserve stereoisomer identities')
        screening = Path(frozen['request']['screening_dir']).resolve()
        first_binding = source / 'selection.json'
    else:
        screening = Path(request.screening_dir).resolve()
        first_binding = screening / 'summary.toml'
    summary = tomllib.loads((screening / 'summary.toml').read_text())
    rules = ScreeningRules.from_mapping(summary['rules'])
    if frozen and _sha256(screening / 'summary.toml') != frozen['screening_summary_sha256']:
        raise ValueError('Original screening summary changed')
    if summary['status'] != 'succeeded' or not summary['complete'] or summary['rules'] != rules.to_dict():
        raise ValueError('Source screening must be complete and match the frozen rules')
    if frozen and frozen['screening_rules'] != rules.to_dict():
        raise ValueError('Source pool and screening rules disagree')
    if summary['rdkit_version'] != rdBase.rdkitVersion:
        raise ValueError('RDKit differs from source screening')
    output.mkdir(parents=True, exist_ok=True)
    import tricycle_reactionopt.screening_rules as runtime
    import tricycle_reactionopt.substrate_classes as predicates
    import tricycle_reactionopt.substrate_selection as pooling

    if summary['implementation_sha256']['screening_rules.py'] != _sha256(Path(runtime.__file__)):
        raise ValueError('Screening predicates differ from the completed source scan')

    state: dict[str, Any] = {
        'status': 'running', 'version': CLASS_VERSION, 'request': asdict(request),
        'identity': 'Canonical isomeric graphs; stereoisomers retained independently',
        'selection_freeze_sha256': frozen['freeze_sha256'] if frozen else None,
        'input_mode': 'frozen-stereoisomer-pools' if frozen else 'complete-strict-screening',
        'historical_prior_used': False,
        'reclustering_performed': False, 'screening_rules': rules.to_dict(),
        'source_bindings': [{'path': str(first_binding.resolve()), 'sha256': _sha256(first_binding)}],
        'code_bindings': {str(path): _sha256(path) for path in
                          (Path(__file__), Path(runtime.__file__), Path(predicates.__file__),
                           Path(pooling.__file__))},
        'rdkit_version': rdBase.rdkitVersion, 'roles': {},
    }
    _save(output / 'classification.json', state)
    _save(output / 'request.json', asdict(request))
    catalog = class_catalog()
    _save(output / 'class-catalog.json', catalog)
    _save(output / 'matching-schemes.json', {'version': CLASS_VERSION,
          'local_smarts': {k: v[0] for k, v in LOCAL_SMARTS.items()},
          'family_smarts': FAMILY_SMARTS,
          'primary_matching': 'Reuse accepted C/N and C#C SMARTS sites; count external heavy neighbors and ring-bond flags on those mapped sites; canonicalize reversal jointly with atom types.',
          'orientation_note': 'Primary ring topology merges reversed masks independently; oriented_ring_bonds retains alignment with center and substitution vector.',
          'extra_substitution': 'External non-H neighbors connected by non-ring bonds; ring continuation edges are omitted.',
          'ring_system': 'Connected component of ring bonds touching a core atom; fused/spiro/bridged are auxiliary multi-label descriptors.',
          'special_sites': 'Aromatic and cumulated cores retain the same graph-count primary classification and separate flags; H-count substitution shortcuts are not used.'})
    conn_out = sqlite3.connect(output / 'classified-substrates.sqlite')
    conn_out.execute('PRAGMA journal_mode=WAL')
    conn_out.execute('''CREATE TABLE molecules (
        role TEXT, isomeric_smiles TEXT, connectivity_smiles TEXT, canonical_smiles TEXT,
        structure_id TEXT, zinc_id TEXT, source_file TEXT, source_line INTEGER,
        source_rows INTEGER, class_id TEXT, features_json TEXT,
        PRIMARY KEY(role,isomeric_smiles))''')
    insert = 'INSERT INTO molecules VALUES (?,?,?,?,?,?,?,?,?,?,?)'
    stats: dict[str, Counter] = {role: Counter() for role in ('ene', 'diene')}
    sources: dict[str, Counter] = {role: Counter() for role in ('ene', 'diene')}
    tags: Counter = Counter()
    executor = None
    try:
        if request.workers > 1:
            executor = ProcessPoolExecutor(max_workers=request.workers,
                       mp_context=multiprocessing.get_context('spawn'),
                       initializer=_initialize, initargs=(rules.to_dict(),))
        else:
            _initialize(rules.to_dict())
        for role in ('ene', 'diene'):
            accepted = screening / f'{role}.csv'
            if frozen:
                accepted = Path(frozen['source_bindings'][role]['path'])
                accepted_digest = frozen['source_bindings'][role]['sha256']
                path = source / f'{role}-pool.sqlite'
            else:
                accepted_digest = summary['output_sha256'][f'{role}.csv']
                pools = output / 'source-pools'
                pools.mkdir(exist_ok=True)
                if _sha256(accepted) != accepted_digest:
                    raise ValueError('Original accepted source file changed')
                pool_conn, _ = pooling._pool(accepted, pools, role)
                pool_conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                pool_conn.close()
                path = pools / f'{role}-pool.sqlite'
            binding = {'path': str(path.resolve()), 'sha256': _sha256(path)}
            if Path(str(path) + '-wal').exists():
                binding['wal_sha256'] = _sha256(Path(str(path) + '-wal'))
            state['source_bindings'].append(binding)
            input_conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
            count, records, connectivities = input_conn.execute(
                'SELECT COUNT(*),SUM(source_rows),COUNT(DISTINCT connectivity_smiles) FROM molecules').fetchone()
            if frozen and (count != frozen['roles'][role]['eligible_stereoisomer_count'] or (
                    connectivities != frozen['roles'][role]['eligible_connectivity_count'])):
                raise ValueError('Source pool identity counts differ from the frozen selection')
            if records != summary['counts'][role]['accepted']:
                raise ValueError('Source provenance counts differ from screening')
            if _sha256(accepted) != accepted_digest:
                raise ValueError('Original accepted source file changed')
            state['source_bindings'].append({'path': str(accepted), 'sha256': _sha256(accepted)})
            done = 0
            source_sum = 0
            with gzip.open(output / f'classified-{role}.csv.gz', 'wt', newline='', compresslevel=1) as stream:
                writer = None
                batches = _input_batches(input_conn, request.batch_size)
                for result in _ordered_results(executor, role, batches, request.workers):
                    database_rows = []
                    for row in result:
                        features = {k: v for k, v in row.items() if k not in
                                    ('isomeric_smiles', 'connectivity_smiles', 'canonical_smiles',
                                     'structure_id', 'zinc_id', 'source_file', 'source_line', 'source_rows')}
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow({k: json.dumps(v, separators=(',', ':'))
                                          if isinstance(v, (tuple, list, dict)) else v for k, v in row.items()})
                        database_rows.append(tuple(row[k] for k in ('isomeric_smiles', 'connectivity_smiles',
                            'canonical_smiles', 'structure_id', 'zinc_id', 'source_file', 'source_line', 'source_rows'))
                            + (row['class_id'], json.dumps(features, separators=(',', ':'))))
                        stats[role][row['class_id']] += 1
                        sources[role][row['class_id']] += row['source_rows']
                        source_sum += row['source_rows']
                        for key in ('aromatic_core', 'cumulated_core'):
                            tags[role, key, str(row[key])] += 1
                        for key in ('local_functional_tags', 'chemical_family_tags', 'ring_system_tags'):
                            for value in row[key]:
                                tags[role, key, value] += 1
                    conn_out.executemany(insert, [(role, *row) for row in database_rows])
                    conn_out.commit()
                    done += len(result)
                    state['roles'][role] = {'classified_stereoisomers': done, 'source_records': source_sum,
                                             'nonempty_primary_classes': len(stats[role])}
                    _save(output / 'classification.json', state)
                    if done % 100000 < request.batch_size:
                        print(f'{role}: classified {done:,}/{count:,} stereoisomers', flush=True)
            input_conn.close()
            if done != count or source_sum != records:
                raise ValueError('Classification does not conserve full source identities/provenance')
            if _sha256(path) != binding['sha256'] or ('wal_sha256' in binding and
                    _sha256(Path(str(path) + '-wal')) != binding['wal_sha256']):
                raise ValueError('Source pool changed during classification')
        if executor is not None:
            executor.shutdown()
            executor = None
        conn_out.execute('CREATE INDEX by_class ON molecules(class_id)')
        conn_out.execute('CREATE INDEX by_connectivity ON molecules(role,connectivity_smiles)')
        conn_out.commit()
        class_connectivities = dict(conn_out.execute(
            'SELECT class_id,COUNT(DISTINCT connectivity_smiles) FROM molecules GROUP BY class_id'))
        catalog_rows = []
        for item in catalog:
            row = dict(item)
            row['substitution_counts'] = json.dumps(row['substitution_counts'], separators=(',', ':'))
            role, identifier = row['role'], row['class_id']
            row.update(stereoisomers=stats[role][identifier], source_records=sources[role][identifier],
                       connectivities=class_connectivities.get(identifier, 0))
            catalog_rows.append(row)
        for filename, rows in [('class-counts.csv', catalog_rows),
                               ('nonempty-class-counts.csv', [r for r in catalog_rows if r['stereoisomers']])]:
            with (output / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(catalog_rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        with (output / 'auxiliary-tag-counts.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['role', 'feature', 'tag', 'stereoisomers'])
            writer.writerows([*key, value] for key, value in sorted(tags.items()))
        for role in ('ene', 'diene'):
            if frozen is None:
                continue
            selected_file = source / f'selected-{role}.csv'
            if _sha256(selected_file) != frozen['roles'][role]['selected_sha256']:
                raise ValueError('Previously selected source file changed')
            with selected_file.open(newline='') as stream:
                selected = list(csv.DictReader(stream))
            for row in selected:
                record = conn_out.execute('SELECT class_id,features_json FROM molecules WHERE role=? AND isomeric_smiles=?',
                                          (role, row['isomeric_smiles'])).fetchone()
                if record is None:
                    raise ValueError('Selected source identity missing from complete classification')
                row.update(class_id=record[0], features_json=record[1])
            with (output / f'selected-{role}-classified.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
                writer.writeheader()
                writer.writerows(selected)
        conn_out.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        conn_out.close()
        if _sha256(first_binding) != state['source_bindings'][0]['sha256']:
            raise ValueError('Frozen source selection changed')
        for path, digest in state['code_bindings'].items():
            if _sha256(Path(path)) != digest:
                raise ValueError('Runtime predicates changed during classification')
        state.update(status='succeeded', theoretical_classes=len(catalog),
                     nonempty_primary_classes=sum(len(v) for v in stats.values()),
                     conservation_verified=True, source_pools_unchanged=True,
                     selected_lists_unchanged=True if frozen else None,
                     representative_selection_performed=False)
        state['outputs'] = {p.name: {'sha256': _sha256(p), 'bytes': p.stat().st_size}
                            for p in sorted(output.iterdir()) if p.is_file()
                            and p.name not in ('classification.json', 'classified-substrates.sqlite-shm',
                                               'classified-substrates.sqlite-wal')}
        _save(output / 'classification.json', state)
        return state
    except BaseException as error:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        conn_out.close()
        state.update(status='failed', error_type=type(error).__name__, error=str(error))
        _save(output / 'classification.json', state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    request = ClassificationRequest(**tomllib.loads(args.request.read_text()))
    if not args.live:
        print(json.dumps({'operation': CLASS_VERSION, 'request': asdict(request),
                          'theoretical_classes': len(class_catalog()), 'network_access': False}, indent=2))
        return
    print(json.dumps(classify(request), indent=2))


if __name__ == '__main__':
    main()
