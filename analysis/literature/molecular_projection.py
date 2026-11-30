"""Sample molecular inventories and project them through a ZINC-only reference fit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import sqlite3
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

from .projections import dump, load, write_csv

DESCRIPTORS = ('heavy_atoms', 'molecular_weight', 'logp', 'tpsa', 'rings', 'rotatable_bonds')


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def split_indices(total: int, first: int, second: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniform sampling without replacement; disjoint audit observations."""
    if min(first, second) < 1 or first + second > total:
        raise ValueError('Sample and audit counts must be positive and fit the population')
    chosen = np.random.default_rng(seed).choice(total, size=first + second, replace=False)
    return np.sort(chosen[:first]), np.sort(chosen[first:])


def sample_stock(config: dict) -> tuple[list[dict], dict]:
    manifest = load(Path(config['source_manifest']))
    entries = sorted(manifest['files'], key=lambda row: row['path'])
    total = sum(row['records'] for row in entries)
    first, second = split_indices(total, config['stock_sample'], config['stock_audit_sample'], config['random_seed'])
    wanted = {int(i): 'stock_fit' for i in first} | {int(i): 'stock_audit' for i in second}
    output, offset = [], 0
    for file_index, entry in enumerate(entries):
        path = Path(config['source_dir']) / entry['path']
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'Stock source changed: {path}')
        count = 0
        with path.open() as stream:
            if stream.readline().split() != ['smiles', 'zinc_id']:
                raise ValueError(f'Unexpected stock header: {path}')
            for line_number, line in enumerate(stream, 2):
                if not line.strip():
                    continue
                group = wanted.get(offset + count)
                if group:
                    smiles, zinc_id = line.split()
                    output.append({'group': group, 'role': 'all', 'source_smiles': smiles,
                                   'zinc_id': zinc_id, 'source_file': entry['path'], 'source_line': line_number,
                                   'population_index': offset + count})
                count += 1
        if count != entry['records']:
            raise ValueError(f'Stock record count changed: {path}')
        offset += count
        if file_index % 200 == 0:
            print(f'Stock sources verified: {file_index + 1}/{len(entries)}', flush=True)
    if len(output) != len(wanted):
        raise ValueError('Incomplete stock sample')
    return output, {'population_records': total, 'files_verified': len(entries),
                    'sampling_unit': 'Source inventory record, before graph deduplication'}


def sample_screened(config: dict, role: str) -> tuple[list[dict], dict]:
    folder = Path(config['classification_dir'])
    classification = load(folder / 'classification.json')
    total = classification['roles'][role]['classified_stereoisomers']
    first, second = split_indices(total, config['screened_sample'], config['screened_audit_sample'],
                                 config['random_seed'] + (1 if role == 'ene' else 2))
    wanted = {int(i): 'screened' for i in first} | {int(i): 'screened_audit' for i in second}
    database = folder / 'classified-substrates.sqlite'
    rows = []
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as conn:
        count = conn.execute('SELECT count(*) FROM molecules WHERE role=?', (role,)).fetchone()[0]
        if count != total:
            raise ValueError('Classified role population disagrees with its manifest')
        query = 'SELECT isomeric_smiles,zinc_id,class_id FROM molecules WHERE role=? ORDER BY isomeric_smiles'
        for index, (smiles, zinc_id, class_id) in enumerate(conn.execute(query, (role,))):
            if index in wanted:
                rows.append({'group': wanted[index], 'role': role, 'source_smiles': smiles,
                             'zinc_id': zinc_id, 'class_id': class_id, 'population_index': index})
    if len(rows) != len(wanted):
        raise ValueError('Incomplete screened sample')
    return rows, {'population_molecules': total, 'sampling_unit': 'Distinct canonical isomeric molecular graph'}


def characterize(arguments: tuple[str, int, int, bool]) -> Any:
    smiles, radius, bits, chirality = arguments
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    identity = Chem.MolToSmiles(mol, isomericSmiles=True)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits, includeChirality=chirality)
    values = [mol.GetNumHeavyAtoms(), cast(Any, Descriptors).MolWt(mol), cast(Any, Crippen).MolLogP(mol),
              rdMolDescriptors.CalcTPSA(mol), rdMolDescriptors.CalcNumRings(mol),
              rdMolDescriptors.CalcNumRotatableBonds(
                  mol, rdMolDescriptors.NumRotatableBondsOptions.NonStrict)]
    return identity, fp.GetFingerprintAsNumPy(mol), values


def verify_sources(config: dict) -> list[dict]:
    folder, selected, history = (Path(config[k]) for k in ('classification_dir', 'selection_dir', 'history_dir'))
    frozen = load(selected / 'selection.json')
    if frozen['status'] != 'succeeded' or frozen['historical_prior_used']:
        raise ValueError('Selection must be completed and independent of history')
    if Path(frozen['request']['classification_dir']).resolve() != folder.resolve():
        raise ValueError('Screened pool must be the source of the selected snapshot')
    classification = load(folder / 'classification.json')
    paths = [Path(config['source_manifest']), folder / 'classification.json', selected / 'selection.json',
             history / 'report-audit.json', history / 'manifest.json']
    for name in ('classified-substrates.sqlite', 'class-counts.csv'):
        path = folder / name
        if digest(path) != classification['outputs'][name]['sha256']:
            raise ValueError(f'Classified inventory changed: {path}')
        paths.append(path)
    for name, expected in frozen['source_bindings'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen selection source changed: {name}')
    for role in ('ene', 'diene'):
        path = selected / f'selected-{role}.csv'
        if digest(path) != frozen['roles'][role]['selected_sha256']:
            raise ValueError('Selected molecules changed')
        paths.append(path)
    history_manifest = {item['path']: item['sha256'] for item in load(history / 'manifest.json')['files']}
    for name in ('figures/retained-pairs.json', 'reactions.csv'):
        path = history / name
        if digest(path) != history_manifest[name]:
            raise ValueError('Historical reference changed')
        paths.append(path)
    if load(history / 'report-audit.json')['source_categories'].keys() != {'Computed'}:
        raise ValueError('Historical reference must be computational-only')
    return [{'path': str(path.resolve()), 'sha256': digest(path)} for path in paths]


def prepare(request: Path) -> Path:
    config = tomllib.loads(request.read_text())
    output = Path(config['output_dir'])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Preparation requires an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    dump(output / 'request.json', config)
    print('Verifying frozen inputs', flush=True)
    bindings = verify_sources(config)
    rows, stock = sample_stock(config)
    populations = {'stock': stock}
    for role in ('ene', 'diene'):
        print(f'Sampling {role} screened population', flush=True)
        sample, populations[role] = sample_screened(config, role)
        rows += sample
        rows += [{'group': 'selected', 'role': role, 'source_smiles': row['isomeric_smiles'],
                  'zinc_id': row['zinc_id'], 'class_id': row['class_id']}
                 for row in read_csv(Path(config['selection_dir']) / f'selected-{role}.csv')]
    history = load(Path(config['history_dir']) / 'figures/retained-pairs.json')
    for role in ('ene', 'diene'):
        by_smiles: dict[str, dict[str, Any]] = {}
        for pair in history:
            entry = by_smiles.setdefault(pair[f'{role}_smiles'], {'records': set(), 'papers': set()})
            entry['records'].update(pair['record_ids'])
            entry['papers'].update(pair['sources'])
        rows += [{'group': 'history', 'role': role, 'source_smiles': smiles,
                  'record_ids': sorted(info['records']), 'sources': sorted(info['papers'])}
                 for smiles, info in sorted(by_smiles.items())]
    raw_smiles = sorted({row['source_smiles'] for row in rows})
    arguments = [(s, config['fingerprint_radius'], config['fingerprint_bits'], config['fingerprint_chirality'])
                 for s in raw_smiles]
    print(f'Characterizing {len(arguments):,} sampled/source molecular graphs', flush=True)
    with ProcessPoolExecutor(max_workers=config['workers']) as pool:
        properties = dict(zip(raw_smiles, pool.map(characterize, arguments, chunksize=200), strict=True))
    molecules: dict[str, Any] = {}
    for value in properties.values():
        if value is not None:
            molecules.setdefault(value[0], value)
    molecule_list = sorted(molecules)
    index = {s: i for i, s in enumerate(molecule_list)}
    np.save(output / 'fingerprints.npy', np.stack([molecules[s][1] for s in molecule_list]))
    np.save(output / 'descriptors.npy', np.array([molecules[s][2] for s in molecule_list]))
    memberships, invalid = [], []
    for row in rows:
        value = properties[row['source_smiles']]
        if value is None:
            if row['group'] not in ('stock_fit', 'stock_audit'):
                raise ValueError('Invalid structure in a previously validated source')
            invalid.append(row)
        else:
            memberships.append({**row, 'molecule_index': index[value[0]]})
    # Canonical molecular identity, rather than a fingerprint collision, joins all spaces.
    write_csv(output / 'molecules.csv', [{'molecule_index': i, 'isomeric_smiles': s} for i, s in enumerate(molecule_list)],
              ['molecule_index', 'isomeric_smiles'])
    dump(output / 'memberships.json', memberships)
    dump(output / 'invalid-source-samples.json', invalid)
    group_counts = {}
    for role in ('all', 'ene', 'diene'):
        for group in sorted({r['group'] for r in memberships if r['role'] == role}):
            items = [r for r in memberships if r['role'] == role and r['group'] == group]
            group_counts[f'{role}/{group}'] = {'records': len(items), 'unique_molecules': len({r['molecule_index'] for r in items})}
    dump(output / 'preparation.json', {
        'populations': populations, 'groups': group_counts, 'unique_molecules': len(molecule_list),
        'invalid_sample_rows': len(invalid), 'source_bindings': bindings,
        'descriptor_definitions': {'rotatable_bonds': 'Whole-molecule RDKit NonStrict'},
        'identity': 'Canonical isomeric graph; atom maps removed, source stereo/isotopes/charges/fragments retained',
        'fit_scope': 'Unique valid molecules in the uniform ZINC inventory-record training sample only',
        'roles': 'Separate single-molecule ene and diene projections in one shared ZINC reference frame',
        'sample_weighting': 'ZINC sampled uniformly over source records then collapsed by molecular graph; screened pools sampled uniformly over unique graphs',
        'request_binding': {'path': str(request.resolve()), 'sha256': digest(request)},
        'files': {name: digest(output / name) for name in
                  ('request.json', 'fingerprints.npy', 'descriptors.npy', 'memberships.json', 'molecules.csv')},
        'generator_sha256': digest(Path(__file__)),
    })
    print(json.dumps(group_counts, indent=2), flush=True)
    return output


def sample_audit(output: Path) -> dict:
    from scipy.stats import ks_2samp, wasserstein_distance

    membership = load(output / 'memberships.json')
    descriptors = np.load(output / 'descriptors.npy')
    comparisons: list[dict[str, Any]] = []
    # Retain sampled-record weighting for this diagnostic, including repeated graph identities.
    for role, first, second in [('all', 'stock_fit', 'stock_audit'),
                                ('ene', 'screened', 'screened_audit'), ('diene', 'screened', 'screened_audit')]:
        a = [r['molecule_index'] for r in membership if r['role'] == role and r['group'] == first]
        b = [r['molecule_index'] for r in membership if r['role'] == role and r['group'] == second]
        for col, name in enumerate(DESCRIPTORS):
            x, y = descriptors[a, col], descriptors[b, col]
            spread = np.std(np.concatenate([x, y]))
            comparisons.append({'role': role, 'descriptor': name, 'display_sample': len(a), 'audit_sample': len(b),
                                'ks_distance': float(ks_2samp(x, y).statistic),
                                'standardized_mean_difference': float(abs(x.mean() - y.mean()) / spread) if spread else 0.0,
                                'wasserstein_distance': float(wasserstein_distance(x, y))})
    write_csv(output / 'sampling-descriptor-audit.csv', comparisons, list(comparisons[0]))
    config = load(output / 'request.json')
    full_counts = read_csv(Path(config['classification_dir']) / 'class-counts.csv')
    class_rows, class_tv = [], {}
    for role in ('ene', 'diene'):
        sampled = Counter(r['class_id'] for r in membership if r['group'] == 'screened' and r['role'] == role)
        full = {r['class_id']: int(r['stereoisomers']) for r in full_counts if r['role'] == role}
        n, total = sum(sampled.values()), sum(full.values())
        class_tv[role] = 0.5 * sum(abs(sampled[k] / n - v / total) for k, v in full.items())
        class_rows += [{'role': role, 'class_id': k, 'population': v, 'sample': sampled[k],
                        'population_fraction': v / total, 'sample_fraction': sampled[k] / n} for k, v in full.items()]
    write_csv(output / 'sampling-class-audit.csv', class_rows, list(class_rows[0]))
    result = {'maximum_descriptor_ks_distance': max(r['ks_distance'] for r in comparisons),
              'maximum_standardized_mean_difference': max(r['standardized_mean_difference'] for r in comparisons),
              'screened_class_total_variation': class_tv,
              'interpretation': 'Descriptive random-sample checks, not proof of identical distributions or full rare-motif coverage; no sample was tuned using these results.'}
    dump(output / 'sampling-audit.json', result)
    return result


def fit_reference(x: np.ndarray, training_indices: np.ndarray, pca: Any, umap: Any) -> Any:
    """Fit both models on stock alone; transform each other unique graph exactly once."""
    training_indices = np.unique(training_indices)
    if not len(training_indices):
        raise ValueError('An explicit stock training set is required')
    train = x[training_indices].astype(np.float32)
    print(f'Fitting stock-only PCA: {len(train):,} molecules', flush=True)
    pca.fit(train)
    scores = pca.transform(x.astype(np.float32))
    print('Fitting stock-only UMAP', flush=True)
    umap.fit(scores[training_indices])
    coordinates = np.empty((len(x), 2), dtype=np.float32)
    coordinates[training_indices] = umap.embedding_
    other = np.setdiff1d(np.arange(len(x)), training_indices)
    print(f'Transforming {len(other):,} other molecules without refitting', flush=True)
    if len(other):
        coordinates[other] = umap.transform(scores[other])
    if not np.isfinite(scores).all() or not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite projection coordinates')
    return scores, coordinates


def project(output: Path) -> None:
    import joblib
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]
    from umap import UMAP

    if (output / 'embedding-metadata.json').exists():
        raise FileExistsError('Completed model fit cannot be overwritten')
    preparation = load(output / 'preparation.json')
    for name, expected in preparation['files'].items():
        if digest(output / name) != expected:
            raise ValueError(f'Prepared input changed: {name}')
    config, members = load(output / 'request.json'), load(output / 'memberships.json')
    train = np.array(sorted({r['molecule_index'] for r in members if r['group'] == 'stock_fit'}))
    x = np.load(output / 'fingerprints.npy')
    pca = PCA(n_components=config['pca_components'], svd_solver='randomized', whiten=False,
              random_state=config['random_seed'])
    umap = UMAP(n_components=2, n_neighbors=config['umap_neighbors'], min_dist=config['umap_min_dist'],
                metric='euclidean', random_state=config['random_seed'], transform_seed=config['random_seed'],
                n_jobs=1, n_epochs=config['umap_epochs'])
    with threadpool_limits(limits=config['workers']):
        scores, coords = fit_reference(x, train, pca, umap)
    np.save(output / 'pca-scores.npy', scores)
    np.save(output / 'umap.npy', coords)
    np.save(output / 'training-molecule-indices.npy', train)
    joblib.dump(pca, output / 'stock-pca.joblib', compress=3)
    joblib.dump(umap, output / 'stock-umap.joblib', compress=3)
    # Distance to the fitted reference diagnoses extrapolation in the UMAP input space.
    print('Auditing distance to the stock reference', flush=True)
    with threadpool_limits(limits=config['workers']):
        nearest = NearestNeighbors(n_neighbors=1, algorithm='brute', n_jobs=config['workers']).fit(scores[train])
        distances = nearest.kneighbors(scores, return_distance=True)[0][:, 0]
    np.save(output / 'nearest-stock-pca-distance.npy', distances)
    distance_summary = {}
    for role, group in sorted({(r['role'], r['group']) for r in members}):
        indices = sorted({r['molecule_index'] for r in members if r['role'] == role and r['group'] == group})
        distance_summary[f'{role}/{group}'] = dict(zip(('median', 'p95', 'maximum'),
            map(float, np.quantile(distances[indices], [0.5, 0.95, 1])), strict=True))
    metadata = {
        'fit_scope': 'ZINC instock training sample only; PCA and UMAP share the same training graph indices',
        'training_molecules': len(train), 'transformed_unique_molecules': len(x) - len(train),
        'role_feature_encoding': 'One 2048-bit single-molecule ECFP6; no reactant-pair concatenation',
        'same_graph_same_coordinates_across_groups_and_roles': True,
        'pca_configuration': pca.get_params(), 'umap_configuration': {
            key: getattr(umap, key) for key in ('n_components', 'n_neighbors', 'min_dist', 'metric',
                                              'random_state', 'transform_seed', 'n_jobs', 'n_epochs')},
        'pca_explained_variance_ratios': pca.explained_variance_ratio_.tolist(),
        'pca_retained_variance': float(pca.explained_variance_ratio_.sum()),
        'nonlinear_input': 'First 50 stock-fitted unwhitened PCA components; Euclidean distance, not Tanimoto',
        'nearest_reference_distance': distance_summary,
        'versions': {name: importlib.metadata.version(name) for name in
                     ('numpy', 'rdkit', 'scikit-learn', 'umap-learn', 'numba', 'matplotlib', 'joblib')},
        'code_sha256': digest(Path(__file__)),
        'files': {name: digest(output / name) for name in ('pca-scores.npy', 'umap.npy',
                  'training-molecule-indices.npy', 'stock-pca.joblib', 'stock-umap.joblib')},
        'references': ['https://umap-learn.readthedocs.io/en/latest/transform.html',
                       'https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html'],
    }
    dump(output / 'embedding-metadata.json', metadata)
    sample_audit(output)
    print('Projection and sampling audits complete', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'project', 'render'))
    parser.add_argument('path', type=Path, help='TOML request for prepare, output directory otherwise')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.path)
    elif args.stage == 'project':
        project(args.path)
    else:
        from .molecular_projection_report import render
        render(args.path)


if __name__ == '__main__':
    main()
