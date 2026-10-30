"""Compare Cartesian candidate pools with observed ordered pairs without expansion."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from .molecular_projection import digest, fit_reference, read_csv
from .molecular_projection_report import group_indices
from .projections import dump, load, write_csv

GROUPS = ('stock', 'screened', 'selected', 'history')


def sample_pairs(ene: np.ndarray, diene: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Uniform ordered pairs within supplied molecule inventories; no Cartesian table."""
    total = len(ene) * len(diene)
    if not 0 < size <= total:
        raise ValueError('Pair sample must be positive and fit the Cartesian population')
    indices = np.random.default_rng(seed).choice(total, size=size, replace=False)
    return np.column_stack((ene[indices // len(diene)], diene[indices % len(diene)]))


def cartesian_counts(ene_labels: np.ndarray, diene_labels: np.ndarray, clusters: int) -> np.ndarray:
    """Rows are diene clusters, columns are ene clusters."""
    return np.outer(np.bincount(diene_labels, minlength=clusters),
                    np.bincount(ene_labels, minlength=clusters))


def observed_counts(pairs: np.ndarray, labels: np.ndarray, clusters: int) -> np.ndarray:
    counts = np.zeros((clusters, clusters), dtype=np.int64)
    np.add.at(counts, (labels[pairs[:, 1]], labels[pairs[:, 0]]), 1)
    return counts


def pair_features(fingerprints: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return np.concatenate((fingerprints[pairs[:, 0]], fingerprints[pairs[:, 1]]), axis=1)


def verify_manifest(folder: Path, names: list[str]) -> list[dict]:
    inventory = {row['path']: row['sha256'] for row in load(folder / 'manifest.json')['files']}
    bindings = []
    for name in names:
        path = folder / name
        actual = digest(path)
        if inventory.get(name) != actual:
            raise ValueError(f'Input binding changed: {path}')
        bindings.append({'path': str(path.resolve()), 'sha256': actual})
    return bindings


def prepare(request: Path) -> Path:
    import joblib
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

    config = tomllib.loads(request.read_text())
    source, output = Path(config['molecular_dir']), Path(config['output_dir'])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Preparation requires an empty output directory')
    source_request = load(source / 'request.json')
    names = ['request.json', 'preparation.json', 'fingerprints.npy', 'memberships.json',
             'molecules.csv', 'pca-scores.npy', 'embedding-metadata.json']
    bindings = verify_manifest(source, names)
    history_dir = Path(source_request['history_dir'])
    bindings += verify_manifest(history_dir, ['figures/retained-pairs.json', 'reactions.csv'])
    original = load(source / 'preparation.json')
    expected_history = next(r['sha256'] for r in original['source_bindings']
                            if r['path'] == str((history_dir / 'figures/retained-pairs.json').resolve()))
    if expected_history != bindings[-2]['sha256']:
        raise ValueError('History must match the molecular reference snapshot')
    output.mkdir(parents=True, exist_ok=True)
    dump(output / 'request.json', config)
    members = load(source / 'memberships.json')
    stock = group_indices(members, 'ene', 'stock_fit')
    inventories = {'stock': (stock, stock)}
    for group in ('screened', 'selected'):
        inventories[group] = (group_indices(members, 'ene', group), group_indices(members, 'diene', group))
    pairs = {g: sample_pairs(*inventories[g], config['pair_sample'], config['random_seed'] + i)
             for i, g in enumerate(inventories)}
    identities = {r['isomeric_smiles']: int(r['molecule_index']) for r in read_csv(source / 'molecules.csv')}
    history = load(history_dir / 'figures/retained-pairs.json')
    pairs['history'] = np.array([[identities[r['ene_smiles']], identities[r['diene_smiles']]] for r in history])
    if len(np.unique(pairs['history'], axis=0)) != len(history):
        raise ValueError('Historical pair identities are not unique')
    union, inverse = np.unique(np.concatenate([pairs[g] for g in GROUPS]), axis=0, return_inverse=True)
    offsets = np.cumsum([0] + [len(pairs[g]) for g in GROUPS])
    groups = {g: inverse[offsets[i]:offsets[i + 1]].tolist() for i, g in enumerate(GROUPS)}
    np.save(output / 'pairs.npy', union)
    dump(output / 'groups.json', groups)
    write_csv(output / 'historical-pair-provenance.csv', [
        {'pair_index': groups['history'][i], 'pair_id': r['pair_id'],
         'record_ids': json.dumps(r['record_ids']), 'sources': json.dumps(r['sources'])}
        for i, r in enumerate(history)], ['pair_index', 'pair_id', 'record_ids', 'sources'])

    print('Fitting structural clusters on stock-only molecular PCA scores', flush=True)
    scores = np.load(source / 'pca-scores.npy')
    clusters = config['clusters']
    model = MiniBatchKMeans(n_clusters=clusters, batch_size=config['cluster_batch_size'],
                           n_init=config['cluster_n_init'], random_state=config['random_seed'])
    with threadpool_limits(limits=config['workers']):
        model.fit(scores[stock])
        labels = model.predict(scores)
    # One stock-trained molecular partition is reused on both ordered role axes.
    order = np.argsort(model.cluster_centers_[:, 0], kind='stable')
    relabel = np.argsort(order)
    labels = relabel[labels]
    np.save(output / 'molecular-clusters.npy', labels)
    np.save(output / 'cluster-order.npy', order)
    joblib.dump(model, output / 'stock-molecular-clusters.joblib', compress=3)
    counts: dict[str, Any] = {g: cartesian_counts(labels[e], labels[d], clusters) for g, (e, d) in inventories.items()}
    counts['history'] = observed_counts(pairs['history'], labels, clusters)
    np.savez_compressed(output / 'cluster-counts.npz', **counts)
    audit = {}
    for group, audit_group in [('stock', 'stock_audit'), ('screened', 'screened_audit')]:
        e, d = [group_indices(members, role, audit_group) for role in ('ene', 'diene')]
        # stock_audit has the same unrestricted role semantics as stock_fit.
        if group == 'stock':
            e = d = np.array(sorted({r['molecule_index'] for r in members if r['group'] == 'stock_audit'}))
        check = cartesian_counts(labels[e], labels[d], clusters)
        a, b = counts[group] / counts[group].sum(), check / check.sum()
        audit[group] = {'independent_molecular_sample_sizes': [len(e), len(d)],
                        'cluster_pair_total_variation': float(np.abs(a - b).sum() / 2)}
    # Pair draw variation around the exact product of the finite molecular inventories.
    for group in inventories:
        sampled = observed_counts(pairs[group], labels, clusters)
        target = counts[group] / counts[group].sum()
        audit.setdefault(group, {})['pair_draw_cluster_total_variation'] = float(
            np.abs(sampled / sampled.sum() - target).sum() / 2)
    dump(output / 'sampling-audit.json', audit)
    pop = original['populations']
    populations = {'stock': pop['stock']['population_records'] ** 2,
                   'screened': pop['ene']['population_molecules'] * pop['diene']['population_molecules'],
                   'selected': len(inventories['selected'][0]) * len(inventories['selected'][1]),
                   'history': len(history)}
    stats = {g: {'population_pairs': populations[g], 'plotted_pairs': len(pairs[g]),
                 'heatmap_pair_denominator': int(counts[g].sum()),
                 'heatmap_nonempty_cells': int(np.count_nonzero(counts[g])),
                 'molecular_sample_sizes': [len(x) for x in inventories[g]] if g in inventories else None,
                 'heatmap_status': 'sample estimate' if g in ('stock', 'screened') else 'complete count'}
             for g in GROUPS}
    dump(output / 'preparation.json', {
        'groups': stats, 'unique_pairs': len(union), 'source_bindings': bindings,
        'request_binding': {'path': str(request.resolve()), 'sha256': digest(request)},
        'feature_encoding': 'Ordered concatenation of chiral ECFP6: ene first, diene second; 4096 bits',
        'sampling': 'Two-stage empirical product for stock/screened: reuse uniform molecular samples, '
                    'then sample unique ordered pairs uniformly. Selected pairs sample the full Cartesian pool.',
        'stock_scope': 'Unrestricted stock x stock structural background, including self-pairs; not a feasible reaction pool',
        'history_scope': 'Every retained observed ordered pair once; no Cartesian completion or observation weighting',
        'cluster_scope': 'MiniBatchKMeans fit on stock-only molecular PCA50 scores; shared role axes, ordered by center PC1',
        'cluster_configuration': model.get_params(),
        'files': {n: digest(output / n) for n in ('request.json', 'pairs.npy', 'groups.json', 'cluster-counts.npz')},
        'code_sha256': digest(Path(__file__)),
    })
    print(json.dumps(stats, indent=2), flush=True)
    return output


def project(output: Path) -> None:
    import joblib
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    from umap import UMAP

    if (output / 'embedding-metadata.json').exists():
        raise FileExistsError('Completed fits cannot be overwritten')
    prep, config = load(output / 'preparation.json'), load(output / 'request.json')
    for name, expected in prep['files'].items():
        if digest(output / name) != expected:
            raise ValueError(f'Prepared input changed: {name}')
    source = Path(config['molecular_dir'])
    for binding in prep['source_bindings']:
        if digest(Path(binding['path'])) != binding['sha256']:
            raise ValueError(f'Source changed: {binding["path"]}')
    pairs, groups = np.load(output / 'pairs.npy'), load(output / 'groups.json')
    x = pair_features(np.load(source / 'fingerprints.npy'), pairs)
    train = np.array(groups['stock'])
    pca = PCA(n_components=config['pca_components'], svd_solver='randomized', whiten=False,
              random_state=config['random_seed'])
    umap = UMAP(n_components=2, n_neighbors=config['umap_neighbors'], min_dist=config['umap_min_dist'],
                metric='euclidean', random_state=config['random_seed'], transform_seed=config['random_seed'],
                n_jobs=1, n_epochs=config['umap_epochs'])
    print(f'Fitting ordered-pair reference: {len(train):,} stock pairs, {x.shape[1]:,} features', flush=True)
    with threadpool_limits(limits=config['workers']):
        scores, coords = fit_reference(x, train, pca, umap)
    np.save(output / 'pca-scores.npy', scores)
    np.save(output / 'umap.npy', coords)
    np.save(output / 'training-pair-indices.npy', np.sort(train))
    joblib.dump(pca, output / 'stock-pair-pca.joblib', compress=3)
    joblib.dump(umap, output / 'stock-pair-umap.joblib', compress=3)
    checks = {'stock_only_pca_samples': int(pca.n_samples_) == len(train),
              'stock_only_pca_mean': bool(np.allclose(pca.mean_, x[train].mean(axis=0), atol=1e-6)),
              'stock_only_umap_input': bool(np.array_equal(umap._raw_data, scores[np.sort(train)])),
              'stock_embedding_preserved': bool(np.array_equal(coords[np.sort(train)], umap.embedding_)),
              'finite_coordinates': bool(np.isfinite(scores).all() and np.isfinite(coords).all()),
              'historical_pairs_complete': len(groups['history']) == prep['groups']['history']['population_pairs']}
    if not all(checks.values()):
        raise ValueError(f'Model validation failed: {checks}')
    dump(output / 'model-validation.json', checks)
    dump(output / 'embedding-metadata.json', {
        'fit_scope': 'Only sampled stock x stock ordered pairs; all other unique pairs transformed once',
        'pca_configuration': pca.get_params(),
        'umap_configuration': {k: getattr(umap, k) for k in ('n_neighbors', 'min_dist', 'n_epochs', 'metric',
                                                           'random_state', 'transform_seed', 'n_jobs')},
        'pca_explained_variance_ratios': pca.explained_variance_ratio_.tolist(),
        'pca_retained_variance': float(pca.explained_variance_ratio_.sum()),
        'training_pairs': len(train), 'transformed_unique_pairs': len(pairs) - len(train),
        'versions': {n: importlib.metadata.version(n) for n in ('numpy', 'scikit-learn', 'umap-learn', 'matplotlib', 'rdkit')},
        'files': {n: digest(output / n) for n in ('pca-scores.npy', 'umap.npy', 'training-pair-indices.npy',
                                                'stock-pair-pca.joblib', 'stock-pair-umap.joblib')},
    })
    print('Pair projection and model checks complete', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'project', 'render'))
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.path)
    elif args.stage == 'project':
        project(args.path)
    else:
        from .pair_space_report import render
        render(args.path)


if __name__ == '__main__':
    main()
