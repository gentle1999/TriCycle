"""Compare a frozen, history-independent ZINC selection to historical DA pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tricycle_reactionopt.substrate_selection import connectivity, stereoisomer_identity

from .projections import dump, load, project, sha256, write_csv


def read_csv(path: Path) -> list[dict]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def stock_connectivity_availability(selection: Path, frozen: dict, role: str,
                                   keys: set[str]) -> tuple[set[str], list[dict]]:
    """Read the inventory belonging to the explicit selection schema, read-only."""
    schema = frozen.get('schema_version')
    bindings = []
    if schema == 'stratified-substrate-selection-v1':
        source = Path(frozen['request']['classification_dir'])
        for name in ('classification.json', 'classified-substrates.sqlite'):
            path = source / name
            digest = sha256(path)
            if digest != frozen['source_bindings'][str(path)]:
                raise ValueError('Frozen classified inventory changed')
            bindings.append({'path': str(path.resolve()), 'sha256': digest})
        database = source / 'classified-substrates.sqlite'
        query = 'SELECT 1 FROM molecules WHERE role=? AND connectivity_smiles=?'
        parameter_prefix = (role,)
    elif schema == 'substrate-selection-v2':
        database = selection / f'{role}-pool.sqlite'
        query = 'SELECT 1 FROM molecules WHERE connectivity_smiles=?'
        parameter_prefix = ()
        bindings.append({'path': str(database.resolve()), 'sha256': sha256(database)})
    else:
        raise ValueError('Unsupported frozen selection schema')
    wal = Path(str(database) + '-wal')
    if wal.exists() and wal.stat().st_size:
        raise ValueError('Frozen inventory must be checkpointed')
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as conn:
        available = {key for key in keys if conn.execute(query, (*parameter_prefix, key)).fetchone()}
    return available, bindings


def prepare(selection: Path, history: Path, output: Path, *, samples: int = 100000,
            seed: int = 42, history_pairs: Path | None = None) -> None:
    """Freeze verification precedes all access to historical molecular data."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Projection output must be empty')
    frozen = load(selection / 'selection.json')
    if frozen['status'] != 'succeeded' or frozen['historical_prior_used']:
        raise ValueError('Only a completed history-independent selection is admissible')
    if not frozen['selection_frozen_before_historical_comparison']:
        raise ValueError('Selected lists were not frozen')
    if history_pairs is None:
        raise ValueError('Source historical pairs retaining available stereo are required')
    selected = {}
    for role in ('ene', 'diene'):
        path = selection / f'selected-{role}.csv'
        if sha256(path) != frozen['roles'][role]['selected_sha256']:
            raise ValueError('Selected substrate list changed after freezing')
        selected[role] = read_csv(path)
    # Historical files are first read after selection success and hash validation.
    historical = read_csv(history / 'historical-connectivity-pairs.csv')
    history_molecules = read_csv(history / 'historical-connectivity-substrates.csv')
    historical_stereo = load(history_pairs)
    historical_keys = {(r['ene_connectivity'], r['diene_connectivity']) for r in historical}
    if {(connectivity(stereoisomer_identity(r['ene_smiles'])),
         connectivity(stereoisomer_identity(r['diene_smiles']))) for r in historical_stereo} != historical_keys:
        raise ValueError('Stereo-preserving historical input differs from frozen connectivity scope')
    output.mkdir(parents=True, exist_ok=True)
    ne, nd = len(selected['ene']), len(selected['diene'])
    total = ne * nd
    if samples > total:
        raise ValueError('Requested sample exceeds complete Cartesian product')
    combinations = np.lib.format.open_memmap(output / 'combination-indices.npy', mode='w+',
                                             dtype=np.uint32, shape=(total, 2))
    for e in range(ne):
        combinations[e * nd:(e + 1) * nd, 0] = e
        combinations[e * nd:(e + 1) * nd, 1] = np.arange(nd, dtype=np.uint32)
    combinations.flush()
    del combinations
    chosen_pairs = np.sort(np.random.default_rng(seed).choice(total, size=samples, replace=False))
    np.save(output / 'sampled-combination-indices.npy', chosen_pairs)
    pairs = {}
    for index in chosen_pairs:
        e, d = int(index) // nd, int(index) % nd
        key = selected['ene'][e]['isomeric_smiles'], selected['diene'][d]['isomeric_smiles']
        pairs[key] = {'ene_smiles': key[0], 'diene_smiles': key[1], 'zinc_sample': True,
                      'zinc_pair_index': int(index), 'source_types': [], 'record_ids': [],
                      'original_pair_ids': []}
    overlap = 0
    historical_groups = {}
    for row in historical_stereo:
        key = tuple(stereoisomer_identity(row[f'{role}_smiles']) for role in ('ene', 'diene'))
        group = historical_groups.setdefault(key, {'source_types': set(), 'record_ids': set(),
                                                  'original_pair_ids': set()})
        group['source_types'].update(row['source_types'])
        group['record_ids'].update(row['record_ids'])
        group['original_pair_ids'].add(row['pair_id'])
    for key, row in historical_groups.items():
        if key in pairs:
            overlap += 1
        pair = pairs.setdefault(key, {'ene_smiles': key[0], 'diene_smiles': key[1],
                                     'zinc_sample': False, 'zinc_pair_index': None})
        pair.update(**{name: sorted(value) for name, value in row.items()})
    pair_rows = []
    for key, pair in sorted(pairs.items()):
        pair['pair_id'] = 'PAIR_' + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        pair_rows.append(pair)
    dump(output / 'pairs.json', pair_rows)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048,
                                                          includeChirality=frozen['fingerprint']['includeChirality'])
    fingerprints = {}
    for pair in pair_rows:
        for role in ('ene', 'diene'):
            smiles = pair[f'{role}_smiles']
            if smiles not in fingerprints:
                fingerprints[smiles] = generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles))
    x = np.empty((len(pair_rows), 4096), dtype=np.uint8)
    for i, pair in enumerate(pair_rows):
        x[i, :2048] = fingerprints[pair['ene_smiles']]
        x[i, 2048:] = fingerprints[pair['diene_smiles']]
    np.savez_compressed(output / 'fingerprints.npz', ecfp6=x)
    # Exact connectivity availability is measured after selection, never used as a prior.
    coverage = {}
    inventory_bindings = []
    coverage_generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048,
                                                                   includeChirality=False)
    for role in ('ene', 'diene'):
        history_keys = {r['connectivity_smiles'] for r in history_molecules if r['role'] == role}
        selected_keys = {r['connectivity_smiles'] for r in selected[role]}
        available, bindings = stock_connectivity_availability(selection, frozen, role, history_keys)
        inventory_bindings.extend(bindings)
        coverage[role] = {'historical_connectivities': len(history_keys),
                          'available_in_screened_stock': len(available),
                          'present_in_frozen_selection': len(history_keys & selected_keys)}
        lookup = {r['connectivity_smiles']: coverage_generator.GetFingerprint(Chem.MolFromSmiles(r['connectivity_smiles']))
                  for r in history_molecules if r['role'] == role}
        from rdkit import DataStructs

        historical_keys = sorted(lookup)
        historical_fps = [lookup[s] for s in historical_keys]
        similarities = []
        for row in selected[role]:
            fp = coverage_generator.GetFingerprint(Chem.MolFromSmiles(row['connectivity_smiles']))
            values = DataStructs.BulkTanimotoSimilarity(fp, historical_fps)
            best = int(np.argmax(values))
            similarities.append({'role': role, 'isomeric_smiles': row['isomeric_smiles'],
                                 'connectivity_smiles': row['connectivity_smiles'],
                                 'zinc_id': row['zinc_id'], 'exact_historical_connectivity': row['connectivity_smiles'] in history_keys,
                                 'maximum_historical_tanimoto': values[best],
                                 'nearest_historical_smiles': historical_keys[best]})
        write_csv(output / f'{role}-historical-similarity.csv', similarities, list(similarities[0]))
    selected_keys = {role: {r['connectivity_smiles'] for r in selected[role]} for role in selected}
    available_pairs = sum(r['ene_connectivity'] in selected_keys['ene'] and
                          r['diene_connectivity'] in selected_keys['diene'] for r in historical)
    configuration = {
        'ordered_role_features': '[ECFP6(ene), ECFP6(diene)]',
        'fingerprint': {'radius': 3, 'bits_per_role': 2048,
                        'includeChirality': frozen['fingerprint']['includeChirality']},
        'selection_identity': 'Specified stereoisomers retained; only identical isomeric graphs deduplicated',
        'historical_similarity_fingerprint_chirality': False,
        'historical_stereo_missing_is_not_an_exclusion': True,
        'complete_cartesian_pairs': total, 'selected_ene': ne, 'selected_diene': nd,
        'zinc_pairs_sampled_without_replacement': samples, 'random_seed': seed,
        'all_historical_connectivity_pairs': len(historical), 'joint_unique_pairs': len(pair_rows),
        'all_historical_stereochemical_pairs': len(historical_groups),
        'sampled_zinc_pairs_also_historical': overlap,
        'historical_pair_availability_in_frozen_selection': available_pairs,
        'molecule_connectivity_coverage': coverage, 'historical_prior_used_in_selection': False,
        'selection_freeze_sha256': frozen['freeze_sha256'],
        'fingerprints_sha256': sha256(output / 'fingerprints.npz'),
        'pairs_sha256': sha256(output / 'pairs.json'),
        'source_bindings': [{'path': str(p.resolve()), 'sha256': sha256(p)} for p in (
            selection / 'selection.json', selection / 'selected-ene.csv', selection / 'selected-diene.csv',
            history / 'historical-connectivity-pairs.csv', history / 'historical-connectivity-substrates.csv',
            history_pairs)],
        'renderer_preparation_code_sha256': sha256(Path(__file__)),
        'inventory_source_bindings': list({b['path']: b for b in inventory_bindings}.values()),
    }
    dump(output / 'preparation.json', configuration)
    dump(output / 'combination-space.json', {
        'unit': 'Ordered substrate pair, not an enumerated product or executed reaction',
        'count': total, 'index_dtype': 'uint32', 'index_shape': [total, 2],
        'index_file': 'combination-indices.npy', 'pair_index': 'ene_index * diene_count + diene_index',
        'role_row_order': 'Zero-based CSV data-row order in frozen selected-ene.csv / selected-diene.csv',
        'source_selection_freeze_sha256': frozen['freeze_sha256'],
    })
    print(json.dumps(configuration, indent=2), flush=True)


def render(output: Path) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.markers import MarkerStyle

    data = load(output / 'preparation.json')
    pairs = load(output / 'pairs.json')
    if sha256(output / 'pairs.json') != data['pairs_sha256']:
        raise ValueError('Projection identities changed')
    coords = {'PCA': np.load(output / 'pca-scores.npy')[:, :2],
              't-SNE': np.load(output / 'tsne.npy'), 'UMAP': np.load(output / 'umap.npy')}
    masks = {
        'stock': np.array([p['zinc_sample'] and not p['source_types'] for p in pairs]),
        'computed': np.array([p['source_types'] == ['Computed'] for p in pairs]),
        'experimental': np.array([p['source_types'] == ['Experimental'] for p in pairs]),
        'mixed': np.array([len(p['source_types']) == 2 for p in pairs]),
        'shared': np.array([p['zinc_sample'] and bool(p['source_types']) for p in pairs]),
    }
    if not np.all(sum(masks[k].astype(int) for k in ['stock', 'computed', 'experimental', 'mixed']) == 1):
        raise ValueError('Pair source categories do not form a complete partition')
    colors = {'stock': '#72B7A1', 'computed': '#4C78A8', 'experimental': '#E69F00'}
    historical_alpha = 0.25
    plt.rcParams.update({'font.size': 11, 'svg.fonttype': 'none', 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.9))
    variance = np.load(output / 'pca-explained-variance-ratio.npy')
    for ax, (name, xy) in zip(axes, coords.items(), strict=True):
        if xy.shape != (len(pairs), 2) or not np.isfinite(xy).all():
            raise ValueError('Incomplete or nonfinite projection coordinates')
        for category, size, alpha in [('stock', 2, 0.12), ('computed', 4, historical_alpha),
                                      ('experimental', 18, historical_alpha)]:
            subset = xy[masks[category]]
            ax.scatter(subset[:, 0], subset[:, 1], s=size, c=colors[category], alpha=alpha,
                       linewidths=0, rasterized=True)
        subset = xy[masks['mixed']]
        for side, color in [('left', colors['computed']), ('right', colors['experimental'])]:
            ax.scatter(subset[:, 0], subset[:, 1], s=25, c=color, linewidths=0,
                       marker=MarkerStyle('o', fillstyle=side), alpha=historical_alpha)
        subset = xy[masks['shared']]
        ax.scatter(subset[:, 0], subset[:, 1], s=29, facecolors='none', edgecolors='#24866A',
                   linewidths=0.7, alpha=historical_alpha)
        ax.set_title(name, fontweight='bold')
        ax.set_xlabel(f'PC1 ({variance[0]:.1%})' if name == 'PCA' else f'{name} 1')
        ax.set_ylabel(f'PC2 ({variance[1]:.1%})' if name == 'PCA' else f'{name} 2')
    legend = [Line2D([], [], marker='o', linestyle='', color=colors['stock'],
                     label=f'ZINC combinations: {data["zinc_pairs_sampled_without_replacement"]:,} sampled'),
              Line2D([], [], marker='o', linestyle='', color=colors['computed'], label='Historical computed')]
    if masks['experimental'].any() or masks['mixed'].any():
        legend.append(Line2D([], [], marker='o', linestyle='', color=colors['experimental'],
                             label='Historical experimental'))
    if masks['mixed'].any():
        legend.append(Line2D([], [], marker='o', linestyle='', color=colors['computed'],
                             markerfacecoloralt=colors['experimental'], fillstyle='left',
                             label='Both historical source types'))
    if masks['shared'].any():
        legend.append(Line2D([], [], marker='o', linestyle='', markerfacecolor='none', color='#24866A',
                             label='Also present in sampled ZINC combinations'))
    fig.legend(handles=legend, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.025))
    fig.suptitle('ZINC DA candidate combinations and historical substrate space', y=0.98, fontsize=16)
    fig.text(0.5, 0.915, f'ECFP6, radius 3, 2,048 bits per role; chirality={data["fingerprint"]["includeChirality"]}; '
             f'{data["all_historical_stereochemical_pairs"]:,} historical pairs retained', ha='center', fontsize=11)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.25, wspace=0.28)
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(output / f'joint-ecfp6-projections.{ext}', dpi=240)
    plt.close(fig)
    fields = ['pair_id', 'zinc_sample', 'source_types', 'zinc_pair_index', 'ene_smiles', 'diene_smiles',
              'pca_1', 'pca_2', 'tsne_1', 'tsne_2', 'umap_1', 'umap_2']
    rows = [{**p, **dict(zip(fields[-6:], [*coords['PCA'][i], *coords['t-SNE'][i], *coords['UMAP'][i]], strict=True))}
            for i, p in enumerate(pairs)]
    write_csv(output / 'projection-coordinates.csv', rows, fields)
    dump(output / 'figure-audit.json', {'displayed_unique_pairs': len(pairs),
        'category_counts': {k: int(v.sum()) for k, v in masks.items()},
        'all_panels_share_pair_order': True, 'coordinates_finite': True,
        'historical_prior_used_in_selection': False, 'zinc_pair_sample_clearly_labelled': True,
        'marker_opacity': {'stock': 0.12, 'computed': historical_alpha,
                           'experimental': historical_alpha, 'mixed': historical_alpha,
                           'shared_outline': historical_alpha},
        'renderer_code_sha256': sha256(Path(__file__)),
        'representation': 'Stereo-preserving substrate pairs; ECFP6 concatenated by ordered role; shared joint fits',
        'fingerprint_chirality': data['fingerprint']['includeChirality'],
        'nonlinear_distances': 'Euclidean on the same 50 unwhitened PCA scores, not Tanimoto',
        'scope': 'Descriptive candidate structures; no reaction success or coverage proven by 2D proximity'})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'project', 'render'])
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--history', type=Path)
    parser.add_argument('--history-pairs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=100000)
    args = parser.parse_args()
    if args.stage == 'prepare':
        if args.selection is None or args.history is None or args.history_pairs is None:
            parser.error('prepare requires --selection, --history and --history-pairs')
        prepare(args.selection, args.history, args.out, samples=args.samples,
                history_pairs=args.history_pairs)
    elif args.stage == 'project':
        project(args.out)
    else:
        render(args.out)


if __name__ == '__main__':
    main()
