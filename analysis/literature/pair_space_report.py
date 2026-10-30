"""Render normalized Cartesian heatmaps and stock-trained ordered-pair projections."""

from __future__ import annotations

import string
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.text import Text

from .molecular_projection import digest, read_csv
from .pair_space import GROUPS
from .projections import dump, load, write_csv

COLORS = {'stock': '#A6ADB4', 'screened': '#009E73', 'selected': '#D89000', 'history': '#8064A2'}
NAMES = {'stock': 'ZINC instock', 'screened': 'Screened pool', 'selected': 'Final sample', 'history': 'Historical pairs'}


def save_figure(fig: Any, path: Path) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    clipped = []
    texts = []
    inactive_tick_labels: set[int] = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    inactive_tick_labels.update((id(tick.label1), id(tick.label2)))
    for artist in fig.findobj(match=Text):
        if id(artist) in inactive_tick_labels or not artist.get_visible() or not artist.get_text().strip():
            continue
        bounds = artist.get_window_extent(renderer)
        if bounds.width == 0 or bounds.height == 0:
            continue
        texts.append({'text': artist.get_text(), 'bounds_pixels': list(map(float, bounds.bounds))})
        if bounds.x0 < canvas.x0 - 1 or bounds.y0 < canvas.y0 - 1 or bounds.x1 > canvas.x1 + 1 or bounds.y1 > canvas.y1 + 1:
            clipped.append(artist.get_text())
    dump(path.with_suffix('.layout.json'), {'canvas_pixels': [canvas.width, canvas.height],
                                           'text_outside_canvas': clipped, 'texts': texts})
    if clipped:
        raise ValueError(f'Text outside figure canvas: {clipped}')
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(path.with_suffix('.' + ext), dpi=240, facecolor='white')
    plt.close(fig)


def render(output: Path) -> None:
    config, prep = load(output / 'request.json'), load(output / 'preparation.json')
    metadata, groups = load(output / 'embedding-metadata.json'), load(output / 'groups.json')
    stock_n = len(groups['stock'])
    history_n = len(groups['history'])
    selected_total = prep['groups']['selected']['population_pairs']
    for name, expected in metadata['files'].items():
        if digest(output / name) != expected:
            raise ValueError(f'Embedding artifact changed: {name}')
    for name, expected in prep['files'].items():
        if digest(output / name) != expected:
            raise ValueError(f'Prepared artifact changed: {name}')
    folder = output / 'figures'
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    coordinates = {'PCA': np.load(output / 'pca-scores.npy')[:, :2], 'UMAP': np.load(output / 'umap.npy')}
    limits = {}
    for method, coords in coordinates.items():
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        pad = np.maximum(hi - lo, 1) * .045
        limits[method] = (lo - pad, hi + pad)
    fig, axes = plt.subplots(2, 5, figsize=(23, 10.4))
    fig.subplots_adjust(left=.052, right=.985, bottom=.115, top=.82, wspace=.22, hspace=.33)
    titles = ['ZINC reference', 'Screened + ZINC', 'Final sample + ZINC', 'Historical + ZINC', 'All four spaces']
    for row, (method, coords) in enumerate(coordinates.items()):
        for col in range(5):
            ax = axes[row, col]
            shown = [GROUPS[col]] if col < 4 else list(GROUPS)
            if col in (1, 2, 3):
                shown.insert(0, 'stock')
            for group in shown:
                points = coords[groups[group]]
                ax.scatter(*points.T, s=1.1 if group == 'stock' else 1.8,
                           alpha=.08 if group == 'stock' else .12, color=COLORS[group],
                           linewidths=0, rasterized=True, zorder=1 + GROUPS.index(group))
            lo, hi = limits[method]
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
            if method == 'PCA':
                var = metadata['pca_explained_variance_ratios']
                ax.set_xlabel(f'Pair PC1 ({100 * var[0]:.1f}%)')
                ax.set_ylabel(f'Pair PC2 ({100 * var[1]:.1f}%)' if col == 0 else '')
            else:
                ax.set_xlabel('Pair UMAP 1')
                ax.set_ylabel('Pair UMAP 2' if col == 0 else '')
            ax.tick_params(labelsize=9)
            if col:
                ax.tick_params(labelleft=False)
            ax.text(-.06, 1.04, string.ascii_lowercase[row * 5 + col], transform=ax.transAxes,
                    weight='bold', fontsize=14)
            if row == 0:
                subtitle = f'n = {len(groups[GROUPS[col]]):,} pairs' if col < 4 else 'Shared pair coordinates'
                ax.set_title(titles[col] + '\n' + subtitle, fontsize=12, pad=14)
    fig.suptitle('Combinatorial molecular space in a ZINC-trained pair reference', fontsize=20, y=.967)
    fig.text(.5, .922, f'Ordered ene + diene fingerprints  |  PCA and UMAP fit only on {stock_n:,} ZINC reference pairs',
             ha='center', fontsize=12)
    fig.legend([Line2D([], [], color=COLORS[g], marker='o', linestyle='none', markersize=6)
                for g in GROUPS], [NAMES[g] for g in GROUPS],
               loc='upper center', bbox_to_anchor=(.5, .9), ncol=4, frameon=False)
    fig.text(.5, .035, 'Each point represents one ordered substrate pair. All sampled pairs are shown; visual point density is not normalized. '
             f'\nStock / screened: two-stage random samples; final: {len(groups["selected"]):,} '
             f'of {selected_total:,} combinations; '
             'history: all recorded pairs. Candidate combinations do not imply reaction feasibility.',
             ha='center', fontsize=10, linespacing=1.7)
    save_figure(fig, folder / 'pair-space-five-views')

    counts = np.load(output / 'cluster-counts.npz')
    fractions = {g: counts[g] / counts[g].sum() for g in GROUPS}
    low = min(p[p > 0].min() for p in fractions.values())
    high = max(p.max() for p in fractions.values())
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#eeeeee')
    fig, axes = plt.subplots(1, 4, figsize=(20, 6.6))
    fig.subplots_adjust(left=.055, right=.89, bottom=.24, top=.76, wspace=.22)
    for i, group in enumerate(GROUPS):
        ax = axes[i]
        p = fractions[group]
        im = ax.imshow(np.ma.masked_equal(p, 0), origin='lower', cmap=cmap,
                       norm=LogNorm(vmin=low, vmax=high), interpolation='nearest',
                       extent=(.5, config['clusters'] + .5, .5, config['clusters'] + .5))
        ax.set_xlabel('Ene structural cluster')
        if i == 0:
            ax.set_ylabel('Diene structural cluster')
        ticks = np.unique(np.rint(np.linspace(1, config['clusters'], 5)).astype(int))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        status = prep['groups'][group]['heatmap_status'].capitalize()
        ax.set_title(NAMES[group] + '\n' + status, fontsize=12, pad=12)
        ax.text(-.08, 1.05, string.ascii_lowercase[i], transform=ax.transAxes, fontsize=14, weight='bold')
    cax = fig.add_axes([.915, .29, .013, .43])
    fig.colorbar(im, cax=cax, label='Fraction of pairs (log scale)')
    fig.suptitle('Where candidate combinations and historical pairs occur', fontsize=20, y=.94)
    fig.text(.5, .86, 'One stock-trained partition on both role axes; identical cluster order and color scale in every panel',
             ha='center', fontsize=12)
    fig.text(.5, .09, 'Stock and screened: outer products of 50,000-molecule samples per role. '
             'Final sample: exact counts across 2,000 × 5,000 combinations.\nHistory: observed pairs only; no Cartesian completion. '
             'Gray cells contain zero counted pairs. Cluster IDs are categorical, ordered by stock PC1.',
             ha='center', fontsize=11, linespacing=1.8)
    save_figure(fig, folder / 'pair-cluster-heatmaps')

    pairs = np.load(output / 'pairs.npy')
    molecules = read_csv(Path(config['molecular_dir']) / 'molecules.csv')
    names = {int(r['molecule_index']): r['isomeric_smiles'] for r in molecules}
    membership: dict[int, list[str]] = {i: [] for i in range(len(pairs))}
    for group, indices in groups.items():
        for i in indices:
            membership[i].append(group)
    rows = [{'pair_index': i, 'ene_smiles': names[int(e)], 'diene_smiles': names[int(d)],
             'groups': '|'.join(membership[i]), 'pc1': float(coordinates['PCA'][i, 0]),
             'pc2': float(coordinates['PCA'][i, 1]), 'umap1': float(coordinates['UMAP'][i, 0]),
             'umap2': float(coordinates['UMAP'][i, 1])} for i, (e, d) in enumerate(pairs)]
    write_csv(output / 'pair-coordinates.csv', rows, list(rows[0]))
    heatmap_rows = [{'group': g, 'ene_cluster': j + 1, 'diene_cluster': i + 1,
                     'count': int(counts[g][i, j]), 'fraction': float(fractions[g][i, j])}
                    for g in GROUPS for i in range(config['clusters']) for j in range(config['clusters'])]
    write_csv(output / 'cluster-pair-counts.csv', heatmap_rows, list(heatmap_rows[0]))
    caption = (
        'Ordered substrate-pair distributions in a ZINC-only reference. Columns show stock alone, '
        'screened plus stock, final sample plus stock, historical plus stock, and all four spaces. '
        'Rows show PCA and UMAP. Chiral ECFP6 fingerprints are concatenated in ene/diene order '
        f'(4096 bits); unwhitened PCA{config["pca_components"]} and Euclidean UMAP fit only the same {stock_n:,} stock pairs. '
        'All other unique pairs use transform, and shared graph pairs have identical coordinates. '
        f'Each sampled group has {config["pair_sample"]:,} pairs; all {history_n:,} historical pairs are included once. '
        'Each point represents one ordered substrate pair. Marker area is 1.1 points squared with '
        'alpha 0.08 for stock and 1.8 points squared with alpha 0.12 for other groups. '
        'Groups are drawn in stock, screened, selected, historical order; overlap can obscure earlier points. '
        'Visual point density is not normalized across groups. All points '
        'are retained within common axis limits. The unrestricted ZINC x ZINC background is not '
        'an eligible reaction pool. Stock and screened distributions are two-stage estimates '
        'conditional on existing molecular samples, not direct uniform draws from the full pair pools. '
        'Historical pairs are recorded combinations, not the product of historical molecular sets. '
        'Neither projection distance nor empty displayed regions establish reactivity or absence '
        'of rare structures. UMAP transformation may compress structures outside its training support.'
    )
    dump(output / 'captions-and-alt-text.json', {
        'projection_caption': caption,
        'projection_alt_text': 'Ten panels compare four ordered-pair inventories in common PCA and UMAP coordinates. '
                               'Gray is the stock reference, green screened combinations, orange final combinations, '
                               'and purple observed historical pairs; the last column overlays all four.',
        'heatmap_caption': f'{config["clusters"]} stock-trained MiniBatchKMeans clusters of single-molecule PCA50 scores '
                           'are shared by ene columns and diene rows. Candidate cell counts are products of '
                           'role-specific cluster counts; historical cells count observed pairs only. Each panel '
                           'is normalized by its own total. Shared logarithmic colors show pair fractions and '
                           'gray shows zero counts. Stock and screened are sample estimates; selected and '
                           'historical counts are complete for their frozen inventories. Cluster order follows '
                           'center PC1 and does not make adjacent IDs a chemical distance measure.',
        'heatmap_alt_text': 'Four 40-by-40 heatmaps compare normalized pair frequencies under the same structural '
                            'partition. The first three represent Cartesian candidate combinations and the fourth '
                            'represents only observed historical pairings.',
    })
    dump(output / 'figure-specification.json', {
        'claim': 'Compare structural distributions of Cartesian candidate inventories with actual historical pairs',
        'projection_layout': '2 rows (PCA, UMAP) x 5 columns; columns 2-4 overlay on stock',
        'heatmap_layout': '1 x 4 with common logarithmic scale; categorical axes are not overlaid',
        'colors': COLORS, 'normalization': 'Raw pair scatter; heatmaps alone use unit probability mass',
        'scatter': {'stock_size': 1.1, 'other_size': 1.8, 'stock_alpha': .08, 'other_alpha': .12,
                    'draw_order': list(GROUPS), 'all_sampled_pairs_shown': True},
        'uncertainty': 'Descriptive distributions; no confidence intervals or inferential claims',
    })
    dump(output / 'visual-claim-ledger.json', [
        {'claim': 'Selected heatmap covers all candidate pairs without expansion',
         'evidence': ['cluster-counts.npz', 'preparation.json'], 'boundary': 'Candidate pairing is not feasibility'},
        {'claim': 'Historical heatmap preserves observed pair associations',
         'evidence': ['historical-pair-provenance.csv'], 'boundary': 'Not an exhaustive literature inventory'},
        {'claim': 'All pair projections share stock-only fitted reducers',
         'evidence': ['model-validation.json', 'embedding-metadata.json'], 'boundary': '2D geometry is descriptive'},
    ])
    quality = {'DATA_STATUS': 'PROVIDED', 'STYLE_STATUS': 'UNVERIFIED', 'REPRODUCIBILITY_STATUS': 'CODED',
               'EXPORT_STATUS': 'READY', 'INTEGRITY_STATUS': 'PASS_WITH_WARNINGS',
               'visual_review_complete': False, 'all_points_inside_axes': True,
               'axis_limits': {k: [a.tolist() for a in v] for k, v in limits.items()},
               'warnings': ['Two-stage molecular sampling does not guarantee rare-pair coverage.',
                            'PCA truncation and UMAP transformation distort distances.',
                            'Raw scatter density is not normalized; overlap can obscure earlier groups.'],
               'renderer_sha256': digest(Path(__file__))}
    dump(output / 'figure-quality.json', quality)
    lines = ['# Combinatorial molecular space', '', '![Pair projections](figures/pair-space-five-views.png)', '',
             '![Cluster pair heatmaps](figures/pair-cluster-heatmaps.png)', '',
             '| Space | Population pairs | Projected pairs | Heatmap |', '|---|---:|---:|---|']
    lines += [f'| {NAMES[g]} | {prep["groups"][g]["population_pairs"]:,} | {len(groups[g]):,} | '
              f'{prep["groups"][g]["heatmap_status"]} |' for g in GROUPS]
    lines += ['', '## Methods and interpretation', '', caption, '',
              f'Pair PCA50 retains {metadata["pca_retained_variance"]:.2%} of stock-reference fingerprint variance. '
              'Structural clusters use the previously fitted single-molecule PCA50 reference; its retained '
              'variance is recorded in the source embedding metadata. Heatmaps retain pair associations only '
              'for historical observations; candidate outer products encode independent role inventories.', '',
              'Stock population counts are ordered inventory-record combinations, not unique graph pairs. '
              'The displayed stock sample is graph-deduplicated after source-record sampling. Both stock '
              'roles use the same unrestricted sample and include self-pairing. The P95 screened pool and '
              'final selection are unchanged. Historical attribution and publication-size exclusions are inherited '
              'from the frozen computational release.', '', '## Reproduction', '', '```bash',
              'uv run --project analysis --group chemical-space --locked python -m analysis.literature.pair_space prepare configs/da-pair-space.toml',
              f'uv run --project analysis --group chemical-space --locked python -m analysis.literature.pair_space project {output}',
              f'uv run --project analysis --group chemical-space --locked python -m analysis.literature.pair_space render {output}',
              '```', '', 'Use a fresh output directory for preparation. Models are trusted local joblib artifacts; '
              'do not load untrusted model files. Source hashes, sampled pair identities, fitted models, '
              'sampling diagnostics and coordinates accompany the figures.', '']
    (output / 'pair-space-report.md').write_text('\n'.join(lines))
    dump(output / 'manifest.json', {'files': [{'path': str(p.relative_to(output)), 'sha256': digest(p)}
         for p in sorted(output.rglob('*')) if p.is_file() and p.name not in ('manifest.json', 'pair-space-figures.zip')]})
    with zipfile.ZipFile(output / 'pair-space-figures.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            archive.write(path, path.relative_to(output))
        for name in ('pair-space-report.md', 'captions-and-alt-text.json', 'figure-specification.json',
                     'figure-quality.json', 'visual-claim-ledger.json', 'cluster-pair-counts.csv',
                     'preparation.json', 'embedding-metadata.json', 'model-validation.json', 'sampling-audit.json'):
            archive.write(output / name, name)
    print(f'Figures and report written to {output}', flush=True)
