"""Select an unsupervised ECFP6 substrate collection without historical priors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import sqlite3
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .screening import _sha256
from .screening_rules import ScreeningRules, SubstrateScreener


@dataclass(frozen=True)
class SubstrateSelectionRequest:
    screening_dir: str
    output_dir: str
    ene_count: int = 2000
    diene_count: int = 5000
    random_seed: int = 42
    fingerprint_bits: int = 2048
    fingerprint_threads: int = 16
    fingerprint_chirality: bool = True
    n_init: int = 3
    max_iter: int = 100

    def __post_init__(self) -> None:
        for name in ('ene_count', 'diene_count', 'fingerprint_bits',
                     'fingerprint_threads', 'n_init', 'max_iter'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.random_seed) is not int or self.random_seed < 0:
            raise ValueError('random_seed must be a nonnegative integer')
        if type(self.fingerprint_chirality) is not bool:
            raise ValueError('fingerprint_chirality must be a boolean')
        if not self.screening_dir or not self.output_dir:
            raise ValueError('screening_dir and output_dir are required')


def _save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + '\n')


def connectivity(smiles: str) -> str:
    """Remove stereo only for historical connectivity comparisons."""
    # The strict scanner already canonicalized unmapped source SMILES. Most
    # molecules have no stereo tokens, so avoid redundant graph construction.
    if not any(token in smiles for token in ('@', '/', '\\', ':')):
        return smiles
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid screened molecular graph')
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def stereoisomer_identity(smiles: str) -> str:
    """Canonical identity retaining specified stereo, isotope, charge and fragments."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid screened molecular graph')
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _pool(source: Path, output: Path, role: str) -> tuple[sqlite3.Connection, int]:
    database = output / f'{role}-pool.sqlite'
    if database.exists():
        raise FileExistsError(f'Existing pool cannot be overwritten: {database}')
    conn = sqlite3.connect(database)
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('''CREATE TABLE molecules (
        isomeric_smiles TEXT PRIMARY KEY, connectivity_smiles TEXT, canonical_smiles TEXT, structure_id TEXT,
        zinc_id TEXT, source_file TEXT, source_line INTEGER, source_rows INTEGER)''')
    query = '''INSERT INTO molecules VALUES (?,?,?,?,?,?,?,1)
               ON CONFLICT(isomeric_smiles) DO UPDATE SET source_rows=source_rows+1'''
    with source.open(newline='') as stream:
        batch = []
        for i, row in enumerate(csv.DictReader(stream), 1):
            identity = stereoisomer_identity(row['canonical_smiles'])
            batch.append((identity, connectivity(identity), row['canonical_smiles'],
                          row['structure_id'], row['zinc_id'], row['source_file'], int(row['source_line'])))
            if len(batch) == 10000:
                conn.executemany(query, batch)
                conn.commit()
                batch.clear()
            if i % 200000 == 0:
                print(f'{role}: indexed {i:,} accepted source records', flush=True)
        if batch:
            conn.executemany(query, batch)
            conn.commit()
    count = conn.execute('SELECT COUNT(*) FROM molecules').fetchone()[0]
    conn.execute('CREATE INDEX by_connectivity ON molecules(connectivity_smiles)')
    conn.commit()
    print(f'{role}: {count:,} distinct stereoisomer identities', flush=True)
    return conn, count


def _fingerprints(conn: sqlite3.Connection, bits: int, threads: int, *, chirality: bool):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from scipy.sparse import csr_matrix, vstack

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=bits,
                                                          includeChirality=chirality)
    cursor = conn.execute('SELECT isomeric_smiles FROM molecules ORDER BY isomeric_smiles')
    blocks = []
    total = 0
    while rows := cursor.fetchmany(10000):
        molecules = [Chem.MolFromSmiles(row[0]) for row in rows]
        if any(m is None for m in molecules):
            raise ValueError('Stereoisomer key failed parsing')
        fingerprints = generator.GetFingerprints(molecules, numThreads=threads)
        onbits = [np.asarray(fp.GetOnBits(), dtype=np.int32) for fp in fingerprints]
        indices = np.concatenate(onbits)
        indptr = np.concatenate(([0], np.cumsum([len(v) for v in onbits])))
        blocks.append(csr_matrix((np.ones(len(indices), dtype=np.float32), indices, indptr),
                                 shape=(len(rows), bits)))
        total += len(rows)
        if total % 100000 == 0:
            print(f'Encoded {total:,} ECFP6 molecular fingerprints', flush=True)
    return vstack(blocks, format='csr')


def cluster_representatives(matrix, count: int, *, seed: int,
                            n_init: int, max_iter: int):
    """Bisect ECFP bit vectors and select actual nearest-centroid molecules.

    Euclidean distance in unscaled binary ECFP space is used throughout; this
    is not a claim of Tanimoto/Butina clustering. Stable row order breaks ties.
    """
    from sklearn.cluster import BisectingKMeans

    if len(matrix.shape) != 2 or matrix.shape[0] < count:
        raise ValueError('Insufficient eligible molecules for the requested cluster count')
    model = BisectingKMeans(n_clusters=count, random_state=seed, n_init=n_init,
                           max_iter=max_iter, init='k-means++', algorithm='lloyd',
                           bisecting_strategy='biggest_inertia')
    labels = model.fit_predict(matrix)
    distances = np.empty(matrix.shape[0], dtype=np.float64)
    norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    for start in range(0, len(labels), 10000):
        stop = min(start + 10000, len(labels))
        centers = model.cluster_centers_[labels[start:stop]]
        dot = np.asarray(matrix[start:stop].multiply(centers).sum(axis=1)).ravel()
        distances[start:stop] = norms[start:stop] + np.einsum('ij,ij->i', centers, centers) - 2 * dot
    # Sort once to find each cluster's nearest member without O(N*K) masks.
    order = np.lexsort((np.arange(len(labels)), distances, labels))
    first = np.r_[True, labels[order][1:] != labels[order][:-1]]
    chosen = order[first]
    if len(chosen) != count or len(np.unique(labels)) != count:
        raise ValueError('Clustering did not produce the requested nonempty clusters')
    return chosen, labels, distances, model.cluster_centers_


def _select(request: SubstrateSelectionRequest) -> dict[str, Any]:
    from scipy.sparse import save_npz

    source, output = Path(request.screening_dir), Path(request.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Selection output must be empty')
    summary = tomllib.loads((source / 'summary.toml').read_text())
    if summary['status'] != 'succeeded' or not summary['complete']:
        raise ValueError('Only a complete successful screening collection may be selected')
    rules = ScreeningRules.from_mapping(summary['rules'])
    output.mkdir(parents=True, exist_ok=True)
    _save(output / 'request.json', asdict(request))
    report: dict[str, Any] = {
        'request': asdict(request), 'historical_prior_used': False,
        'schema_version': 'substrate-selection-v2',
        'fingerprint': {'radius': 3, 'bits': request.fingerprint_bits,
                        'includeChirality': request.fingerprint_chirality},
        'clustering': 'BisectingKMeans on unscaled sparse ECFP6 bits; Euclidean distance',
        'representative': 'Nearest actual member to centroid; isomeric SMILES order breaks ties',
        'identity': 'Distinct specified stereoisomers; duplicate identical isomeric graphs share provenance counts',
        'source_bindings': {}, 'roles': {},
        'screening_rules': rules.to_dict(),
        'screening_summary_sha256': _sha256(source / 'summary.toml'),
        'code_sha256': _sha256(Path(__file__)), 'status': 'running',
        'versions': {name: importlib.metadata.version(name) for name in
                     ('rdkit', 'numpy', 'scipy', 'scikit-learn')},
    }
    _save(output / 'selection.json', report)
    columns = ['isomeric_smiles', 'connectivity_smiles', 'canonical_smiles', 'structure_id', 'zinc_id',
               'source_file', 'source_line', 'source_rows', 'cluster_id', 'cluster_size',
               'squared_distance_to_centroid', 'ene_site_count', 'diene_site_count']
    screener = SubstrateScreener(rules)
    for role, target in [('ene', request.ene_count), ('diene', request.diene_count)]:
        input_file = source / f'{role}.csv'
        digest = _sha256(input_file)
        if digest != summary['output_sha256'][input_file.name]:
            raise ValueError('Screened substrate file changed after screening')
        report['source_bindings'][role] = {'path': str(input_file.resolve()), 'sha256': digest}
        conn, count = _pool(input_file, output, role)
        connectivity_count = conn.execute('SELECT COUNT(DISTINCT connectivity_smiles) FROM molecules').fetchone()[0]
        matrix = _fingerprints(conn, request.fingerprint_bits, request.fingerprint_threads,
                               chirality=request.fingerprint_chirality)
        save_npz(output / f'{role}-ecfp6.npz', matrix)
        print(f'{role}: clustering {count:,} structures into {target:,} clusters', flush=True)
        chosen, labels, distances, centers = cluster_representatives(
            matrix, target, seed=request.random_seed, n_init=request.n_init, max_iter=request.max_iter)
        np.save(output / f'{role}-cluster-labels.npy', labels)
        np.save(output / f'{role}-cluster-centers.npy', centers)
        sizes = np.bincount(labels, minlength=target)
        wanted = set(int(i) for i in chosen)
        selected = []
        cursor = conn.execute('SELECT * FROM molecules ORDER BY isomeric_smiles')
        for i, row in enumerate(cursor):
            if i not in wanted:
                continue
            decision = screener.evaluate(row[2])
            if getattr(decision, f'{role}_reason') != 'accepted':
                raise ValueError('Selected original stock stereoisomer fails the strict screening rule')
            selected.append(dict(zip(columns, (*row, int(labels[i]), int(sizes[labels[i]]),
                                                float(max(0.0, distances[i])),
                                                decision.ene_site_count, decision.diene_site_count), strict=True)))
        conn.close()
        with (output / f'selected-{role}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(selected)
        save_npz(output / f'selected-{role}-ecfp6.npz', matrix[np.sort(chosen)])
        report['roles'][role] = {'eligible_stereoisomer_count': count,
                                 'eligible_connectivity_count': connectivity_count,
                                 'selected_connectivity_count': len({r['connectivity_smiles'] for r in selected}),
                                 'selected': len(selected),
                                 'selected_sha256': _sha256(output / f'selected-{role}.csv')}
        _save(output / 'selection.json', report)
    # Enforce exclusive role identity before freezing the independently selected lists.
    conn = sqlite3.connect(output / 'ene-pool.sqlite')
    try:
        conn.execute('ATTACH DATABASE ? AS diene_pool', (str(output / 'diene-pool.sqlite'),))
        overlap = conn.execute('SELECT 1 FROM molecules AS e INNER JOIN diene_pool.molecules AS d '
                               'ON e.connectivity_smiles=d.connectivity_smiles LIMIT 1').fetchone()
        if overlap:
            raise ValueError('Screened role pools contain overlapping connectivity identities')
    finally:
        conn.close()
    report['role_connectivity_pools_disjoint'] = True
    report['role_stereoisomer_pools_disjoint'] = True
    report['status'] = 'succeeded'
    report['selection_frozen_before_historical_comparison'] = True
    report['freeze_sha256'] = hashlib.sha256(json.dumps(report['roles'], sort_keys=True).encode()).hexdigest()
    _save(output / 'selection.json', report)
    return report


def select(request: SubstrateSelectionRequest) -> dict[str, Any]:
    output = Path(request.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Selection output must be empty')
    try:
        return _select(request)
    except BaseException as error:
        path = output / 'selection.json'
        if path.exists():
            report = json.loads(path.read_text())
            report.update(status='failed', error_type=type(error).__name__, error=str(error))
            _save(path, report)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    request = SubstrateSelectionRequest(**tomllib.loads(args.request.read_text()))
    if not args.live:
        print(json.dumps({'status': 'planned', 'source_accessed': False,
                          'request': asdict(request)}, indent=2))
        return
    print(json.dumps(select(request), indent=2))


if __name__ == '__main__':
    main()
