"""Profile heavy-atom sizes in a frozen classified stock pool without selection."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import sqlite3
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .screening import _sha256


def _histogram(task: tuple[str, str, int]) -> tuple[str, dict[int, int], int]:
    from rdkit import Chem

    database, identifier, expected = task
    conn = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    counts: Counter[int] = Counter()
    try:
        for (smiles,) in conn.execute('SELECT isomeric_smiles FROM molecules WHERE class_id=?',
                                      (identifier,)):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError('Frozen substrate failed parsing')
            counts[mol.GetNumHeavyAtoms()] += 1
    finally:
        conn.close()
    if sum(counts.values()) != expected:
        raise ValueError('Heavy-atom profile does not conserve the class inventory')
    return identifier, dict(counts), expected


def quantile(counts: dict[int, int], probability: float) -> int:
    """Inverse empirical CDF: smallest integer size reaching the requested mass."""
    if not counts or not 0 < probability <= 1:
        raise ValueError('A nonempty histogram and probability in (0,1] are required')
    rank = math.ceil(sum(counts.values()) * probability)
    cumulative = 0
    for size in sorted(counts):
        cumulative += counts[size]
        if cumulative >= rank:
            return size
    raise RuntimeError('Histogram quantile failed')


def profile(source: Path, output: Path, workers: int = 16) -> dict:
    from rdkit import rdBase

    if not 1 <= workers <= 64:
        raise ValueError('workers must be from 1 to 64')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Size-profile output must be empty')
    frozen = json.loads((source / 'classification.json').read_text())
    if frozen['status'] != 'succeeded' or not frozen['conservation_verified']:
        raise ValueError('A complete conserved classification is required')
    database = source / 'classified-substrates.sqlite'
    if Path(str(database)+'-wal').exists() and Path(str(database)+'-wal').stat().st_size:
        raise ValueError('Source database must be checkpointed')
    bindings = {name: _sha256(source/name) for name in
                ('classification.json', 'class-counts.csv', 'classified-substrates.sqlite')}
    for name in ('class-counts.csv', 'classified-substrates.sqlite'):
        if bindings[name] != frozen['outputs'][name]['sha256']:
            raise ValueError('Source classification changed')
    with (source / 'class-counts.csv').open(newline='') as stream:
        catalog = list(csv.DictReader(stream))
    tasks = [(str(database), row['class_id'], int(row['stereoisomers'])) for row in catalog
             if int(row['stereoisomers'])]
    output.mkdir(parents=True, exist_ok=True)
    state = {'status': 'running', 'source': str(source.resolve()), 'source_bindings': bindings,
             'code_sha256': _sha256(Path(__file__)), 'rdkit_version': rdBase.rdkitVersion,
             'unit': 'Distinct admitted stereoisomer', 'size_definition': 'RDKit GetNumHeavyAtoms; all molecular fragments, atomic number > 1',
             'quantile_definition': 'Inverse empirical CDF (nearest-rank); retain size <= threshold including ties',
             'completed_classes': 0, 'workers': workers, 'roles': {}}
    status = output / 'size-profile.json'
    status.write_text(json.dumps(state, indent=2)+'\n')
    executor = None
    histograms = {}
    try:
        if workers > 1:
            executor = ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn'))
            results = executor.map(_histogram, tasks)
        else:
            results = map(_histogram, tasks)
        for identifier, counts, _ in results:
            histograms[identifier] = counts
            state['completed_classes'] += 1
            if state['completed_classes'] % 10 == 0:
                print(f"Profiled {state['completed_classes']}/{len(tasks)} classes", flush=True)
        if executor:
            executor.shutdown()
            executor = None
        rows = []
        for role in ('ene', 'diene'):
            counts: Counter[int] = Counter()
            for row in catalog:
                if row['role'] == role:
                    counts.update(histograms.get(row['class_id'], {}))
            total = sum(counts.values())
            if total != frozen['roles'][role]['classified_stereoisomers']:
                raise ValueError('Role inventory does not reconcile')
            state['roles'][role] = {'total': total, 'minimum': min(counts), 'maximum': max(counts),
                'mean': sum(size*n for size, n in counts.items())/total,
                'quantiles': {str(p): quantile(counts,p) for p in (.5,.75,.9,.95,.975,.99,.995,.999,1)},
                'histogram': dict(sorted(counts.items()))}
            cumulative = 0
            for size, n in sorted(counts.items()):
                cumulative += n
                rows.append({'role': role, 'heavy_atom_count': size, 'stereoisomers': n,
                    'cumulative_stereoisomers': cumulative, 'cumulative_percent': 100*cumulative/total,
                    'removed_above_threshold': total-cumulative,
                    'nonempty_classes_retained': sum(any(int(k)<=size and v for k,v in
                        histograms.get(r['class_id'],{}).items()) for r in catalog if r['role']==role)})
        with (output/'heavy-atom-distribution.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output/'class-heavy-atom-histograms.json').write_text(json.dumps(histograms,indent=2)+'\n')
        for name,digest in bindings.items():
            if _sha256(source/name)!=digest:
                raise ValueError('Source changed during profiling')
        state.update(status='succeeded', source_unchanged=True, conservation_verified=True)
        state['outputs']={p.name:{'sha256':_sha256(p),'bytes':p.stat().st_size}
                          for p in output.iterdir() if p.is_file() and p!=status}
        status.write_text(json.dumps(state,indent=2)+'\n')
        return state
    except BaseException as error:
        if executor:
            executor.shutdown(wait=True,cancel_futures=True)
        state.update(status='failed',error_type=type(error).__name__,error=str(error))
        status.write_text(json.dumps(state,indent=2)+'\n')
        raise


@dataclass(frozen=True)
class SizeTruncationRequest:
    classification_dir: str
    output_dir: str
    ene_max_heavy_atoms: int | None = None
    diene_max_heavy_atoms: int | None = None
    workers: int = 16
    quantile_probability: float | None = None

    def __post_init__(self) -> None:
        if not self.classification_dir or not self.output_dir:
            raise ValueError('classification_dir and output_dir are required')
        if type(self.workers) is not int or not 1 <= self.workers <= 64:
            raise ValueError('workers must be an integer from 1 to 64')
        caps = (self.ene_max_heavy_atoms, self.diene_max_heavy_atoms)
        if self.quantile_probability is not None:
            if any(cap is not None for cap in caps):
                raise ValueError('Choose quantile_probability or both explicit caps, never both')
            probability = self.quantile_probability
            if type(probability) not in (float, int) or not 0 < probability <= 1:
                raise ValueError('quantile_probability must be a number in (0,1]')
        elif any(type(cap) is not int or cap < 1 for cap in caps):
            raise ValueError('Both explicit caps must be positive integers, or set quantile_probability')



def _sizes(task: tuple[str, str, int]) -> tuple[str, list[tuple[int, int]]]:
    from rdkit import Chem

    database, identifier, expected = task
    conn = sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    try:
        result = []
        for rowid, smiles in conn.execute('SELECT rowid,isomeric_smiles FROM molecules WHERE class_id=?',
                                          (identifier,)):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError('Source stereoisomer failed parsing')
            result.append((rowid, mol.GetNumHeavyAtoms()))
        if len(result) != expected:
            raise ValueError('Size indexing did not conserve class inventory')
        return identifier, result
    finally:
        conn.close()


def truncate(request: SizeTruncationRequest) -> dict:
    """Apply an explicit-cap or empirical-quantile post-screening size gate and recount existing labels.

    A size gate cannot change a retained molecule's site-bound class. Reusing
    verified labels is exactly equivalent to classifying those same graphs after
    truncation; population counts and sampling quotas must be recomputed.
    """
    from rdkit import rdBase

    from . import screening_rules, substrate_classes
    from .substrate_classes import CLASS_VERSION

    source, output = Path(request.classification_dir), Path(request.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Truncation output must be empty')
    frozen = json.loads((source/'classification.json').read_text())
    if frozen.get('status') != 'succeeded' or frozen.get('version') != CLASS_VERSION or not (
            frozen.get('conservation_verified') and frozen.get('source_pools_unchanged')):
        raise ValueError('A complete conserved source classification is required')
    if request.quantile_probability is not None and frozen.get('post_screening_size_filter'):
        raise ValueError('Quantiles require the complete pre-truncation inventory')
    if frozen['rdkit_version'] != rdBase.rdkitVersion:
        raise ValueError('RDKit differs from the source protocol')
    code = {str(Path(module.__file__)): _sha256(Path(module.__file__))
            for module in (screening_rules, substrate_classes)}
    if any(frozen['code_bindings'][name] != digest for name, digest in code.items()):
        raise ValueError('Class predicates differ from the source protocol')
    code[str(Path(__file__))] = _sha256(Path(__file__))
    bindings = {name: _sha256(source/name) for name in
                ('classification.json', 'class-counts.csv', 'classified-substrates.sqlite')}
    for name in ('class-counts.csv', 'classified-substrates.sqlite'):
        if bindings[name] != frozen['outputs'][name]['sha256']:
            raise ValueError('Source classification changed')
    database = source/'classified-substrates.sqlite'
    wal = Path(str(database)+'-wal')
    if wal.exists() and wal.stat().st_size:
        raise ValueError('Source database must be checkpointed')
    with (source/'class-counts.csv').open(newline='') as stream:
        catalog = list(csv.DictReader(stream))
    tasks = [(str(database.resolve()), r['class_id'], int(r['stereoisomers']))
             for r in catalog if int(r['stereoisomers'])]
    output.mkdir(parents=True, exist_ok=True)
    (output/'request.json').write_text(json.dumps(asdict(request), indent=2)+'\n')
    state = {'status': 'running', 'version': CLASS_VERSION, 'request': asdict(request),
        'rdkit_version': rdBase.rdkitVersion, 'code_bindings': code, 'screening_rules': frozen['screening_rules'],
        'source_bindings': [{'path': str((source/name).resolve()), 'sha256': digest}
                            for name, digest in bindings.items()],
        'historical_prior_used': False, 'reclustering_performed': False,
        'post_screening_size_filter': {'ene_max_heavy_atoms': request.ene_max_heavy_atoms,
            'diene_max_heavy_atoms': request.diene_max_heavy_atoms,
            'quantile_probability': request.quantile_probability,
            'mode': 'empirical_quantile' if request.quantile_probability is not None else 'explicit_caps',
            'quantile_definition': 'Inverse empirical CDF (nearest-rank), separately per full admitted role',
            'comparison': 'heavy_atom_count <= threshold; retain ties',
            'definition': 'RDKit GetNumHeavyAtoms over all molecular fragments'},
        'per_molecule_labels_reused': True, 'class_counts_recomputed_after_size_filter': True,
        'identity': 'Canonical isomeric graphs; no structural normalization or stereo merging',
        'completed_size_classes': 0, 'roles': {}}
    status = output/'classification.json'

    def save() -> None:
        status.write_text(json.dumps(state, indent=2)+'\n')

    save()
    conn = sqlite3.connect(output/'classified-substrates.sqlite', uri=True)
    executor = None
    try:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('ATTACH DATABASE ? AS original',
                     (database.resolve().as_uri()+'?mode=ro&immutable=1',))
        conn.execute('''CREATE TABLE sizes(source_rowid INTEGER PRIMARY KEY,heavy_atom_count INTEGER NOT NULL)''')
        if request.workers > 1:
            executor = ProcessPoolExecutor(max_workers=request.workers,
                mp_context=multiprocessing.get_context('spawn'))
            results = executor.map(_sizes, tasks)
        else:
            results = map(_sizes, tasks)
        for _identifier, rows in results:
            conn.executemany('INSERT INTO sizes VALUES (?,?)', rows)
            conn.commit()
            state['completed_size_classes'] += 1
            save()
            if state['completed_size_classes'] % 10 == 0:
                print(f"Size-indexed {state['completed_size_classes']}/{len(tasks)} classes", flush=True)
        if executor:
            executor.shutdown()
            executor = None
        if conn.execute('SELECT COUNT(*) FROM sizes').fetchone()[0] != sum(
                frozen['roles'][r]['classified_stereoisomers'] for r in ('ene', 'diene')):
            raise ValueError('Size index does not cover the full input pool')
        histograms = {role: {} for role in ('ene', 'diene')}
        for role, size, count in conn.execute(
                'SELECT m.role,s.heavy_atom_count,COUNT(*) FROM original.molecules m '
                'JOIN sizes s ON m.rowid=s.source_rowid GROUP BY m.role,s.heavy_atom_count'):
            histograms[role][size] = count
        caps = {}
        state['full_inventory_heavy_atom_histograms'] = histograms
        for role, counts in histograms.items():
            if not counts or sum(counts.values()) != frozen['roles'][role]['classified_stereoisomers']:
                raise ValueError('Full role size histogram does not conserve the input inventory')
            caps[role] = (quantile(counts, request.quantile_probability)
                          if request.quantile_probability is not None
                          else getattr(request, role+'_max_heavy_atoms'))
            state['post_screening_size_filter'][role+'_max_heavy_atoms'] = caps[role]
        save()
        conn.execute('''CREATE TABLE molecules (
            role TEXT,isomeric_smiles TEXT,connectivity_smiles TEXT,canonical_smiles TEXT,
            structure_id TEXT,zinc_id TEXT,source_file TEXT,source_line INTEGER,source_rows INTEGER,
            class_id TEXT,features_json TEXT,heavy_atom_count INTEGER,
            PRIMARY KEY(role,isomeric_smiles))''')
        columns = ('role,isomeric_smiles,connectivity_smiles,canonical_smiles,structure_id,zinc_id,'
                   'source_file,source_line,source_rows,class_id,features_json')
        projection = ','.join('m.'+name for name in columns.split(','))
        conn.execute(f'INSERT INTO molecules SELECT {projection},s.heavy_atom_count '
            'FROM original.molecules m JOIN sizes s ON m.rowid=s.source_rowid '
            'WHERE (m.role=? AND s.heavy_atom_count<=?) OR (m.role=? AND s.heavy_atom_count<=?) '
            'ORDER BY m.role,m.isomeric_smiles',
            ('ene', caps['ene'], 'diene', caps['diene']))
        conn.execute('CREATE INDEX by_class ON molecules(class_id)')
        conn.execute('CREATE INDEX by_connectivity ON molecules(role,connectivity_smiles)')
        actual = {row[0]: row[1:] for row in conn.execute('SELECT class_id,COUNT(*),SUM(source_rows),'
                  'COUNT(DISTINCT connectivity_smiles) FROM molecules GROUP BY class_id')}
        for row in catalog:
            n, records, connectivities = actual.get(row['class_id'], (0, 0, 0))
            row.update(stereoisomers=n, source_records=records, connectivities=connectivities)
        for name, rows in [('class-counts.csv', catalog),
                            ('nonempty-class-counts.csv', [r for r in catalog if r['stereoisomers']])]:
            with (output/name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(catalog[0]))
                writer.writeheader()
                writer.writerows(rows)
        for role in ('ene', 'diene'):
            count, records, maximum = conn.execute('SELECT COUNT(*),SUM(source_rows),MAX(heavy_atom_count) '
                                                   'FROM molecules WHERE role=?', (role,)).fetchone()
            before = frozen['roles'][role]['classified_stereoisomers']
            limit = caps[role]
            if not count or maximum > limit:
                raise ValueError('Post-filter inventory is empty or exceeds its size cap')
            state['roles'][role] = {'classified_stereoisomers': count, 'source_records': records,
                'nonempty_primary_classes': sum(r['role']==role and bool(r['stereoisomers']) for r in catalog),
                'before_size_filter': before, 'removed_by_size_filter': before-count,
                'retained_percent': 100*count/before, 'maximum_heavy_atom_count': maximum}
        conn.commit()
        conn.execute('DETACH DATABASE original')
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        conn.close()
        for name, digest in bindings.items():
            if _sha256(source/name) != digest:
                raise ValueError('Source changed during truncation')
        if any(_sha256(Path(name)) != digest for name, digest in code.items()):
            raise ValueError('Runtime changed during truncation')
        state.update(status='succeeded', theoretical_classes=len(catalog),
            nonempty_primary_classes=len(actual), conservation_verified=True, source_pools_unchanged=True,
            original_classification_unchanged=True)
        state['outputs'] = {p.name: {'sha256': _sha256(p), 'bytes': p.stat().st_size}
            for p in output.iterdir() if p.is_file() and p.name not in
            ('classification.json', 'classified-substrates.sqlite-shm', 'classified-substrates.sqlite-wal')}
        save()
        return state
    except BaseException as error:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
        conn.close()
        state.update(status='failed', error_type=type(error).__name__, error=str(error))
        save()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    stats = commands.add_parser('profile')
    stats.add_argument('--classification', type=Path, required=True)
    stats.add_argument('--out', type=Path, required=True)
    stats.add_argument('--workers', type=int, default=16)
    stats.add_argument('--live', action='store_true')
    trim = commands.add_parser('truncate')
    trim.add_argument('request', type=Path)
    trim.add_argument('--live', action='store_true')
    args = parser.parse_args()
    if args.command == 'truncate':
        request = SizeTruncationRequest(**tomllib.loads(args.request.read_text()))
        result = truncate(request) if args.live else {'status': 'planned', 'source_accessed': False,
                                                       'request': asdict(request)}
    elif args.live:
        result = profile(args.classification, args.out, args.workers)
    else:
        result = {'status': 'planned', 'source_accessed': False, 'source': str(args.classification),
                  'output': str(args.out), 'workers': args.workers}
    print(json.dumps(result, indent=2))


if __name__=='__main__':
    main()
