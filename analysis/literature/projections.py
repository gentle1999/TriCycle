"""Role-preserving ECFP6 projections of source-bound DA substrate pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator

TYPE_ORDER = ('Experimental', 'Computed', 'Enumerated input')
COLORS = {
    'Computed': '#4C78A8',
    'Experimental': '#E69F00',
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + '\n')


@cache
def canonical_smiles(smiles: str) -> str | None:
    """Remove atom-map labels, retaining source stereo, charges and fragments."""
    if not smiles:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def source_type(row: dict) -> str:
    if row['data_type'] == 'Experimental':
        return 'Experimental'
    if row['evidence_status'] == 'enumerated_input_not_verified_computation':
        return 'Enumerated input'
    method = (row.get('method_and_reference') or row.get('method') or '').lower()
    if any(label in method for label in (
        'experimental kinetics compilation', 'literature kinetics compilation', 'source kinetics dataset',
    )):
        return 'Experimental'
    return 'Computed'


def source_categories(pair: dict) -> tuple[str, ...]:
    """Map inventory evidence tiers to two nonexclusive source categories."""
    types = set(pair['source_types'])
    unknown = types - set(TYPE_ORDER)
    if unknown or not types:
        raise ValueError(f'Unknown or empty source types: {types}')
    return tuple(category for category, present in [
        ('Experimental', 'Experimental' in types),
        ('Computed', bool(types & {'Computed', 'Enumerated input'})),
    ] if present)


def group_pairs(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Use typed source graph fields, never potentially parseable compound codes."""
    groups: dict[tuple[str, str], dict] = {}
    omitted = []
    for record in records:
        reason = None
        if record['data_type'] == 'Source issue':
            reason = 'Source issue, not a reaction observation'
        elif record.get('whole_reactant'):
            reason = 'Intramolecular: independent ene and diene molecules unavailable'
        elif not record.get('ene_smiles') or not record.get('diene_smiles'):
            reason = 'Missing source-bound ene or diene SMILES'
        ene = canonical_smiles(record.get('ene_smiles') or '') if reason is None else None
        diene = canonical_smiles(record.get('diene_smiles') or '') if reason is None else None
        if reason is None and (ene is None or diene is None):
            reason = 'Source SMILES failed RDKit parsing or sanitization'
        if reason:
            omitted.append({'record_id': record['record_id'], 'reason': reason,
                            'sources': record['sources'], 'evidence_status': record['evidence_status']})
            continue
        key = (ene, diene)
        if key not in groups:
            pair_id = 'PAIR_' + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
            groups[key] = {
                'pair_id': pair_id, 'ene_smiles': ene, 'diene_smiles': diene,
                'source_types': set(), 'sources': set(), 'record_ids': [],
                'evidence_statuses': set(), 'verification_statuses': set(),
            }
        group = groups[key]
        group['source_types'].add(source_type(record))
        group['sources'].update(record['sources'].splitlines())
        group['record_ids'].append(record['record_id'])
        group['evidence_statuses'].add(record['evidence_status'])
        group['verification_statuses'].add(record['verification_status'])
    pairs = []
    for group in sorted(groups.values(), key=lambda x: x['pair_id']):
        group['source_type'] = ' + '.join(v for v in TYPE_ORDER if v in group['source_types'])
        group['observation_count'] = len(group['record_ids'])
        for key in ['source_types', 'sources', 'evidence_statuses', 'verification_statuses']:
            group[key] = sorted(group[key])
        pairs.append(group)
    return pairs, omitted


def pair_fingerprints(pairs: list[dict], bits: int = 2048) -> np.ndarray:
    """ECFP6: diameter six (radius three), with stereo enabled, by ordered role."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=bits, includeChirality=True)
    cache = {}
    matrix = np.empty((len(pairs), 2 * bits), dtype=np.uint8)
    for i, pair in enumerate(pairs):
        for role, start in [('ene', 0), ('diene', bits)]:
            smiles = pair[f'{role}_smiles']
            if smiles not in cache:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    raise ValueError(f'Invalid canonical molecule: {smiles}')
                cache[smiles] = generator.GetFingerprintAsNumPy(mol)
            matrix[i, start:start + bits] = cache[smiles]
    return matrix


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value
                             for key, value in row.items() if key in columns})


def prepare(summary: Path, provenance: Path, root: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output must be empty: {output}')
    data = load(summary)
    origins = load(provenance)
    source_files = []
    for binding in origins['source_files']:
        path = root / binding['path']
        if sha256(path) != binding['sha256']:
            raise ValueError(f'Source hash mismatch: {path}')
        source_files.append(path)
    observation_path = next(p for p in source_files if p.name == 'observations.jsonl')
    experimental_path = next(p for p in source_files if 'experimental-scope' in str(p))
    observations = {x['observation_id']: x for x in
                    [json.loads(v) for v in observation_path.read_text().splitlines() if v]}
    exp = {x['record_id']: x for sheet in load(experimental_path)['sheets']
           if sheet['name'] in ['Experimental', 'KineticsPending', 'MechanismPending', 'DielectricPending']
           for x in sheet['rows']}
    rows = data['sheets'][0]['rows']
    records = []
    for row, origin in zip(rows, origins['origin_row_ids'], strict=True):
        native = {}
        if origin['kind'] in ['computed', 'computed_pending']:
            native = observations[origin['source_id']]
        elif origin['kind'] in ['experimental', 'experimental_pending']:
            native = exp[origin['source_id']]
        records.append({**row, 'ene_smiles': native.get('ene_smiles'),
                        'diene_smiles': native.get('diene_smiles')})
    pairs, omitted = group_pairs(records)
    if len(pairs) < 4:
        raise ValueError('At least four source-bound substrate pairs are required')
    fingerprints = pair_fingerprints(pairs)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'fingerprints.npz', ecfp6=fingerprints)
    dump(output / 'pairs.json', pairs)
    columns = ['pair_id', 'ene_smiles', 'diene_smiles', 'source_type', 'observation_count',
               'sources', 'record_ids', 'evidence_statuses', 'verification_statuses']
    write_csv(output / 'pairs.csv', pairs, columns)
    write_csv(output / 'omitted-records.csv', omitted, ['record_id', 'reason', 'sources', 'evidence_status'])
    stats = {
        'input_rows': len(rows), 'eligible_observation_rows': sum(x['observation_count'] for x in pairs),
        'omitted_rows': len(omitted), 'unique_pairs': len(pairs),
        'unique_ene': len({x['ene_smiles'] for x in pairs}),
        'unique_diene': len({x['diene_smiles'] for x in pairs}),
        'pair_counts_by_source_type': dict(Counter(x['source_type'] for x in pairs)),
        'omitted_rows_by_reason': dict(Counter(x['reason'] for x in omitted)),
        'fingerprint_shape': list(fingerprints.shape),
        'distinct_fingerprint_vectors': int(np.unique(fingerprints, axis=0).shape[0]),
        'fingerprint': {'family': 'Morgan ECFP6', 'radius': 3, 'bits_per_role': 2048,
                        'combination': 'ene bits concatenated with diene bits', 'include_chirality': True,
                        'atom_maps': 'Removed', 'scaling': 'No bit-variance standardization',
                        'charge_fragments_tautomers': 'Retained as supplied; no neutralization or tautomer normalization'},
        'source_bindings': [{'path': str(p.resolve()), 'sha256': sha256(p)}
                            for p in [summary, provenance, *source_files]],
        'fingerprints_sha256': sha256(output / 'fingerprints.npz'),
        'pairs_sha256': sha256(output / 'pairs.json'),
    }
    assert stats['eligible_observation_rows'] + stats['omitted_rows'] == len(rows)
    dump(output / 'preparation.json', stats)
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def project(output: Path) -> None:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from umap import UMAP

    stats = load(output / 'preparation.json')
    if sha256(output / 'fingerprints.npz') != stats['fingerprints_sha256']:
        raise ValueError('Fingerprint matrix changed since preparation')
    if sha256(output / 'pairs.json') != stats['pairs_sha256']:
        raise ValueError('Pair table changed since preparation')
    if (output / 'embedding-metadata.json').exists():
        raise FileExistsError('Existing completed projections must not be overwritten')
    x = np.load(output / 'fingerprints.npz')['ecfp6'].astype(np.float32)
    components = min(50, len(x) - 1, x.shape[1])
    config = {
        'random_seed': 42,
        'PCA': {'n_components': components, 'svd_solver': 'randomized', 'whiten': False,
                'random_state': 42},
        't-SNE': {'n_components': 2, 'perplexity': min(30.0, (len(x) - 1) / 3),
                  'learning_rate': 'auto', 'max_iter': 1000, 'early_exaggeration': 12.0,
                  'init': 'pca', 'metric': 'euclidean', 'random_state': 42,
                  'method': 'barnes_hut', 'angle': 0.5, 'n_jobs': 1},
        'UMAP': {'n_components': 2, 'n_neighbors': min(30, len(x) - 1), 'min_dist': 0.1,
                 'metric': 'euclidean', 'random_state': 42, 'n_jobs': 1, 'n_epochs': 500},
        'nonlinear_input': 'Same first 50 unwhitened PCA components (or fewer for tiny inputs); Euclidean distances, not Tanimoto.',
    }
    dump(output / 'embedding-request.json', config)
    print('Fitting PCA', flush=True)
    model = PCA(**config['PCA'])
    scores = model.fit_transform(x)
    np.save(output / 'pca-scores.npy', scores)
    np.save(output / 'pca-components.npy', model.components_)
    np.save(output / 'pca-mean.npy', model.mean_)
    np.save(output / 'pca-explained-variance-ratio.npy', model.explained_variance_ratio_)
    print('Fitting t-SNE', flush=True)
    tsne = TSNE(**config['t-SNE'])
    tsne_scores = tsne.fit_transform(scores)
    np.save(output / 'tsne.npy', tsne_scores)
    print('Fitting UMAP', flush=True)
    umap_scores = UMAP(**config['UMAP']).fit_transform(scores)
    np.save(output / 'umap.npy', umap_scores)
    for coordinates in [scores, tsne_scores, umap_scores]:
        if not np.isfinite(coordinates).all() or len(coordinates) != len(x):
            raise ValueError('Nonfinite or incomplete projection')
    versions = {name: importlib.metadata.version(name) for name in
                ['rdkit', 'numpy', 'matplotlib', 'scikit-learn', 'scipy', 'umap-learn', 'numba', 'pynndescent']}
    metadata = {
        'configuration': config, 'versions': versions,
        'pca_explained_variance_ratios': model.explained_variance_ratio_.tolist(),
        'retained_variance_nonlinear_input': float(model.explained_variance_ratio_.sum()),
        'tsne_KL_divergence': float(tsne.kl_divergence_), 'tsne_completed_iterations': int(tsne.n_iter_),
        'fingerprints_sha256': stats['fingerprints_sha256'], 'pairs_sha256': stats['pairs_sha256'],
        'code_sha256': sha256(Path(__file__)),
        'references': ['https://www.rdkit.org/docs/GettingStartedInPython.html#morgan-fingerprints-circular-fingerprints',
                       'https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html',
                       'https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html',
                       'https://umap-learn.readthedocs.io/en/latest/parameters.html'],
    }
    dump(output / 'embedding-metadata.json', metadata)
    print(json.dumps({'retained_variance': metadata['retained_variance_nonlinear_input'],
                      'KL_divergence': metadata['tsne_KL_divergence']}), flush=True)


def retained_pair_subset(pairs: list[dict], records: list[dict]) -> tuple[list[dict], list[int]]:
    """Trim observations and provenance while preserving saved molecular identities."""
    rows = {row['record_id']: row for row in records}
    if len(rows) != len(records):
        raise ValueError('Duplicate retained record IDs')
    if any(row['catalyst_only_eligibility'] != 'include_data' for row in records):
        raise ValueError('Only included reaction observations may enter the retained projection')
    selected, indices = [], []
    for index, pair in enumerate(pairs):
        retained = [rows[key] for key in pair['record_ids'] if key in rows]
        if not retained:
            continue
        types = {source_type(row) for row in retained}
        selected.append({
            **pair, 'record_ids': [row['record_id'] for row in retained],
            'observation_count': len(retained), 'source_types': sorted(types),
            'source_type': ' + '.join(kind for kind in TYPE_ORDER if kind in types),
            'sources': sorted({source for row in retained for source in row['sources'].splitlines()}),
            'evidence_statuses': sorted({row['evidence_status'] for row in retained}),
            'verification_statuses': sorted({row['verification_status'] for row in retained}),
        })
        indices.append(index)
    return selected, indices


def render(output: Path, *, figure_dir: Path | None = None, pairs_override: Path | None = None,
           retained_records: Path | None = None) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pairs = load(output / 'pairs.json')
    if pairs_override is not None:
        replacements = load(pairs_override)
        for original, replacement in zip(pairs, replacements, strict=True):
            if any(original[key] != replacement[key] for key in
                   ['pair_id', 'ene_smiles', 'diene_smiles', 'record_ids']):
                raise ValueError('Source-category override changed molecular identity or observations')
        pairs = replacements
    metadata = load(output / 'embedding-metadata.json')
    stats = load(output / 'preparation.json')
    coordinates = {
        'PCA': np.load(output / 'pca-scores.npy')[:, :2],
        't-SNE': np.load(output / 'tsne.npy'), 'UMAP': np.load(output / 'umap.npy'),
    }
    figure_dir = output if figure_dir is None else figure_dir
    figure_dir.mkdir(parents=True, exist_ok=True)
    filtered = retained_records is not None
    if filtered:
        with retained_records.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        pairs, indices = retained_pair_subset(pairs, rows)
        if not pairs:
            raise ValueError('No retained pairs to render')
        coordinates = {method: values[indices] for method, values in coordinates.items()}
        retained_ids = {row['record_id'] for row in rows}
        with (output / 'omitted-records.csv').open(newline='') as stream:
            omitted = [row for row in csv.DictReader(stream) if row['record_id'] in retained_ids]
        projected_ids = {key for pair in pairs for key in pair['record_ids']}
        if projected_ids | {row['record_id'] for row in omitted} != retained_ids:
            raise ValueError('Retained records are not fully accounted for by the original projection')
        write_csv(figure_dir / 'omitted-records.csv', omitted,
                  ['record_id', 'reason', 'sources', 'evidence_status'])
        stats = {**stats, 'input_rows': len(rows), 'eligible_observation_rows': len(projected_ids),
                 'omitted_rows': len(omitted), 'unique_pairs': len(pairs),
                 'unique_ene': len({pair['ene_smiles'] for pair in pairs}),
                 'unique_diene': len({pair['diene_smiles'] for pair in pairs}),
                 'pair_counts_by_source_type': dict(Counter(pair['source_type'] for pair in pairs)),
                 'fingerprint_shape': [len(pairs), 4096],
                 'omitted_rows_by_reason': dict(Counter(row['reason'] for row in omitted)),
                 'embedding_fit_scope': 'Original full inventory; retained subset displayed without refitting',
                 'distinct_fingerprint_vectors': int(np.unique(
                     np.load(output / 'fingerprints.npz')['ecfp6'][indices], axis=0).shape[0])}
        for key in ['pairs_sha256', 'fingerprints_sha256']:
            if key in stats:
                stats[f'original_{key}'] = stats.pop(key)
        stats['source_bindings_describe_original_fit'] = True
        dump(figure_dir / 'preparation.json', stats)
        dump(figure_dir / 'retained-pairs.json', pairs)
        dump(figure_dir / 'original-coordinate-indices.json', indices)
    scope_note = ('Retained observations only; original full-space coordinates, no refitting.' if filtered else
                  'Accepted and pending records included.')
    variance = metadata['pca_explained_variance_ratios']
    categories = [source_categories(pair) for pair in pairs]
    experimental = np.array(['Experimental' in group for group in categories])
    computed = np.array(['Computed' in group for group in categories])
    both = experimental & computed
    counts = {'Computed': int(computed.sum()), 'Experimental': int(experimental.sum())}
    overlap_count = int(both.sum())
    groups = [group for group in ('Computed', 'Experimental') if counts[group]]
    computed_only = groups == ['Computed']
    overlap_note = (f'{overlap_count:,} pairs have both sources (two-color points); source counts overlap.'
                    if overlap_count else '')
    styles = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
              'font.size': 9, 'axes.titlesize': 11, 'axes.labelsize': 9,
              'axes.spines.top': False, 'axes.spines.right': False,
              'axes.linewidth': 0.65, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
              'svg.hashsalt': 'da-ecfp6-projections'}
    handles = [Line2D([], [], marker='o', linestyle='', markersize=5, color=COLORS[g],
                      label=f'{g} (n = {counts[g]:,})') for g in groups]

    def panel(ax, method):
        xy = coordinates[method]
        for group, keep in [('Computed', computed & ~experimental),
                            ('Experimental', experimental & ~computed)]:
            small = group == 'Computed'
            ax.scatter(xy[keep, 0], xy[keep, 1], s=3 if small else 9,
                       alpha=0.30 if small else 0.8, c=COLORS[group], edgecolors='none',
                       rasterized=True)
        ax.plot(xy[both, 0], xy[both, 1], linestyle='none', marker='o', markersize=3.6,
                fillstyle='left', markerfacecolor=COLORS['Computed'],
                markerfacecoloralt=COLORS['Experimental'], markeredgecolor='none',
                alpha=0.9, rasterized=True)
        ax.set_title(method, loc='left', pad=8, weight='bold')
        ax.set_xlabel(f'PC1 ({variance[0]:.1%} variance)' if method == 'PCA' else f'{method} 1')
        ax.set_ylabel(f'PC2 ({variance[1]:.1%} variance)' if method == 'PCA' else f'{method} 2')
        ax.tick_params(labelsize=8, length=3)
        ax.margins(0.04)

    with plt.rc_context(styles):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
        fig.subplots_adjust(left=0.065, right=0.985, bottom=0.27, top=0.82, wspace=0.30)
        for letter, ax, method in zip('abc', axes, coordinates, strict=True):
            panel(ax, method)
            ax.text(-0.10, 1.13, letter, transform=ax.transAxes, fontweight='bold', fontsize=12)
        title_scope = 'Computational literature' if computed_only else 'Literature'
        fig.suptitle(f'{title_scope} DA substrate pairs | ECFP6 | n = {len(pairs):,}', y=0.97, fontsize=13)
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.085),
                   ncol=min(3, len(groups)), frameon=False, fontsize=9, columnspacing=1.6)
        fig.text(0.5, 0.025,
                 'Each point is one ordered ene/diene pair. ' + scope_note + ('\n' + overlap_note if overlap_note else ''),
                 ha='center', fontsize=8, color='#555555')
        for extension in ['png', 'svg', 'pdf']:
            fig.savefig(figure_dir / f'ecfp6-projections.{extension}', dpi=300, facecolor='white')
        plt.close(fig)
        for method in coordinates:
            fig, ax = plt.subplots(figsize=(6.5, 6))
            fig.subplots_adjust(left=0.14, right=0.96, top=0.86, bottom=0.27)
            panel(ax, method)
            fig.suptitle(f'ECFP6 substrate-pair space | n = {len(pairs):,}', y=0.96, fontsize=12)
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.025),
                       ncol=2, frameon=False, fontsize=8)
            fig.text(0.5, 0.11, overlap_note or scope_note, ha='center', fontsize=7.5, color='#555555')
            for extension in ['png', 'svg', 'pdf']:
                fig.savefig(figure_dir / f'{method.lower().replace("-", "")}.{extension}', dpi=300, facecolor='white')
            plt.close(fig)
    data = []
    for i, pair in enumerate(pairs):
        row = {**pair, 'inventory_source_type': pair['source_type'],
               'source_type': ' + '.join(categories[i]), 'source_categories': list(categories[i]),
               'has_experimental_source': bool(experimental[i]),
               'has_computational_source': bool(computed[i])}
        for method, prefix in [('PCA', 'pca'), ('t-SNE', 'tsne'), ('UMAP', 'umap')]:
            row[f'{prefix}_1'], row[f'{prefix}_2'] = map(float, coordinates[method][i])
        data.append(row)
    write_csv(figure_dir / 'projection-coordinates.csv', data,
              ['pair_id', 'ene_smiles', 'diene_smiles', 'source_type', 'source_categories',
               'has_experimental_source', 'has_computational_source', 'observation_count',
               'pca_1', 'pca_2', 'tsne_1', 'tsne_2', 'umap_1', 'umap_2', 'sources',
               'record_ids', 'evidence_statuses', 'verification_statuses', 'inventory_source_type'])
    color_caption = ('Blue indicates computational source pairs. ' if computed_only else
                     'Orange indicates experimental sources and blue indicates computational sources. ')
    if overlap_count:
        color_caption += (f'{overlap_count:,} pairs have both source types and use half-blue, half-orange markers. '
                          'Legend counts are nonexclusive source memberships. ')
    caption = (
        f'ECFP6 projections of {len(pairs):,} distinct ordered ene/diene pairs from '
        f'{stats["eligible_observation_rows"]:,} source observations. {color_caption}'
        'Color does not indicate mechanism verification. '
        f'{scope_note} '
        'The two radius-three, 2048-bit Morgan fingerprints are concatenated by role, with chirality enabled. '
        'Atom-map numbers are removed, while source stereo, charge and fragments are retained. '
        'Repeats across products, methods and conditions are collapsed at the canonical ordered reactant-pair level. '
        f'{stats["omitted_rows"]:,} source rows are omitted (see omitted-records.csv); reasons include '
        'intramolecular cases without independent molecular roles and missing/invalid source SMILES. '
        'Compound labels are never interpreted as molecular SMILES. PCA is centered and unwhitened without '
        'bit-variance scaling. The same leading 50 PCA scores feed Euclidean t-SNE and UMAP; '
        f'they retain {metadata["retained_variance_nonlinear_input"]:.1%} of original bit variance. '
        'These nonlinear views do not use Tanimoto distance. Random seed 42; full parameters and versions '
        'are recorded in embedding-metadata.json. Distances, cluster gaps and densities in two dimensions '
        'do not establish reaction feasibility, activation barriers or exhaustive coverage. No inferential '
        'statistics or uncertainty estimates are represented. Points are rasterized in vector exports; text remains editable. '
        f'The {len(pairs):,} reactant pairs produce {stats["distinct_fingerprint_vectors"]:,} distinct bit vectors; '
        'descriptor-identical pairs retain their separate chemical identities.\n'
    )
    if filtered:
        if computed_only:
            caption += 'The displayed historical reference contains computational observations only.\n'
        caption += ('Catalyst-unconfirmed observations and reconstructed input-only candidates are excluded. '
                    'All coordinates, PCA variance labels and nonlinear preprocessing parameters come from '
                    'the original full-inventory fit; these plots display only retained pairs. They are not '
                    'embeddings refitted on the retained dataset.\n')
    else:
        caption += 'Reconstructed enumerated inputs share the computational source color.\n'
    (figure_dir / 'figure-caption.txt').write_text(caption)
    dump(figure_dir / 'figure-audit.json', {
        'same_ordered_pairs_all_panels': True, 'finite_coordinates': all(np.isfinite(x).all().item() for x in coordinates.values()),
        'source_type_counts': dict(counts), 'no_source_labels_parsed_as_smiles': True,
        'source_type_counts_are_nonexclusive': True, 'pairs_with_both_source_types': overlap_count,
        'display_source_colors': {group: COLORS[group] for group in groups},
        'enumerated_inputs_displayed_as': None if filtered else 'Computed',
        'renderer_code_sha256': sha256(Path(__file__)),
        'embedding_directory': str(output.resolve()),
        'source_category_override': str(pairs_override.resolve()) if pairs_override is not None else None,
        'retained_records': str(retained_records.resolve()) if filtered else None,
        'retained_records_sha256': sha256(retained_records) if filtered else None,
        'embedding_refitted': False,
        'displayed_pairs': len(pairs), 'displayed_observations': stats['eligible_observation_rows'],
        'no_product_required_or_generated': True, 'uncertainty': 'Not an inferential figure',
        'claim': 'Descriptive structure distribution and overlap by source type among recoverable intermolecular pairs',
        'visual_review_complete': False,
    })
    dump(figure_dir / 'output-manifest.json', {
        'files': [{'path': p.name, 'sha256': sha256(p)} for p in sorted(figure_dir.iterdir())
                  if p.is_file() and p.name != 'output-manifest.json'],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'project', 'render'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--summary', type=Path)
    parser.add_argument('--provenance', type=Path)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--figure-dir', type=Path)
    parser.add_argument('--pairs-override', type=Path)
    parser.add_argument('--retained-records', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        if args.summary is None or args.provenance is None:
            parser.error('prepare requires --summary and --provenance')
        prepare(args.summary, args.provenance, args.root, args.out)
    elif args.stage == 'project':
        project(args.out)
    else:
        render(args.out, figure_dir=args.figure_dir, pairs_override=args.pairs_override,
               retained_records=args.retained_records)


if __name__ == '__main__':
    main()
