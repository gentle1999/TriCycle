"""Render separate molecular-role comparisons in a fixed ZINC reference frame."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .molecular_projection import digest, read_csv
from .projections import dump, load, write_csv

COLORS = {'stock_fit': '#A6ADB4', 'screened': '#009E73', 'selected': '#D89000', 'history': '#8064A2'}
LABELS = {'stock_fit': 'ZINC instock', 'screened': 'Screened pool (P95)',
          'selected': 'Final sample', 'history': 'Historical computed'}
GROUPS = tuple(COLORS)
FIGURES = ('01-zinc-instock', '02-screened-pool', '03-final-sample', '04-historical-computed', '05-all-spaces')


def group_indices(members: list[dict], role: str, group: str) -> np.ndarray:
    return np.array(sorted({r['molecule_index'] for r in members
                            if r['group'] == group and r['role'] == ('all' if group == 'stock_fit' else role)}), dtype=int)


def render(output: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    meta, preparation = load(output / 'embedding-metadata.json'), load(output / 'preparation.json')
    for record in (meta, preparation):
        for name, expected in record['files'].items():
            if digest(output / name) != expected:
                raise ValueError(f'Projection input changed: {name}')
    members = load(output / 'memberships.json')
    coordinates = {'PCA': np.load(output / 'pca-scores.npy')[:, :2], 'UMAP': np.load(output / 'umap.npy')}
    indices = {role: {group: group_indices(members, role, group) for group in GROUPS} for role in ('ene', 'diene')}
    visible = np.unique(np.concatenate([v for groups in indices.values() for v in groups.values()]))
    limits = {}
    for method, xy in coordinates.items():
        if not np.isfinite(xy).all():
            raise ValueError('Nonfinite figure coordinates')
        low, high = xy[visible].min(axis=0), xy[visible].max(axis=0)
        margin = np.maximum((high - low) * 0.04, 0.1)
        limits[method] = low - margin, high + margin
    figure_dir = output / 'figures/five-space-comparison'
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 10, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.7, 'savefig.facecolor': 'white'})

    def axes_format(ax: Any, method: Any) -> Any:
        low, high = limits[method]
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        variance = meta['pca_explained_variance_ratios']
        ax.set_xlabel(f'PC1 ({variance[0]:.1%} stock variance)' if method == 'PCA' else 'UMAP 1')
        ax.set_ylabel(f'PC2 ({variance[1]:.1%} stock variance)' if method == 'PCA' else 'UMAP 2')
        ax.tick_params(labelsize=8)

    def points(ax: Any, method: Any, role: Any, group: Any, background: Any=False) -> Any:
        xy = coordinates[method][indices[role][group]]
        size = 2 if group in ('stock_fit', 'screened') else 7
        alpha = 0.13 if background else 0.28 if group in ('stock_fit', 'screened') else 0.65
        ax.scatter(xy[:, 0], xy[:, 1], s=size, c=COLORS[group], alpha=alpha,
                   linewidths=0, rasterized=True)

    def export(fig: Any, name: Any) -> Any:
        for suffix in ('png', 'svg', 'pdf'):
            fig.savefig(figure_dir / f'{name}.{suffix}', dpi=240)
        plt.close(fig)

    column_groups = [*((group,) for group in GROUPS), GROUPS]
    for figure_index, shown_groups in enumerate(column_groups):
        combined = len(shown_groups) > 1
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        for row, role in enumerate(('ene', 'diene')):
            for col, method in enumerate(coordinates):
                ax = axes[row, col]
                if not combined and shown_groups != ('stock_fit',):
                    points(ax, method, role, 'stock_fit', background=True)
                for group in shown_groups:
                    points(ax, method, role, group, background=combined and group in ('stock_fit', 'screened'))
                axes_format(ax, method)
                count_note = '' if combined else f' | n = {len(indices[role][shown_groups[0]]):,}'
                ax.set_title(f'{role.capitalize()} | {method}{count_note}', loc='left', weight='bold')
        handles = [Line2D([], [], marker='o', linestyle='', color=COLORS[group], label=LABELS[group])
                   for group in (('stock_fit', *shown_groups) if not combined and shown_groups != ('stock_fit',) else shown_groups)]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.055), ncol=len(handles), frameon=False)
        title = 'All four molecular spaces' if combined else LABELS[shown_groups[0]]
        fig.suptitle(f'{title} in the stock-trained reference', fontsize=17, y=0.98)
        note = ('The same unrestricted stock reference is shown in both role rows.' if shown_groups == ('stock_fit',)
                else 'Single-molecule ECFP6; shared stock-only PCA/UMAP fit. Ene and diene analyzed separately.')
        fig.text(0.5, 0.025, note, ha='center', fontsize=10)
        fig.subplots_adjust(left=0.085, right=0.98, top=0.93, bottom=0.15, wspace=0.25, hspace=0.30)
        export(fig, FIGURES[figure_index])

    # One native multipanel figure, preserving shared data coordinates and vector text.
    fig, axes = plt.subplots(4, 5, figsize=(23, 17))
    row_specs = [('ene', 'PCA'), ('ene', 'UMAP'), ('diene', 'PCA'), ('diene', 'UMAP')]
    for row, (role, method) in enumerate(row_specs):
        for col, shown_groups in enumerate(column_groups):
            ax = axes[row, col]
            combined = len(shown_groups) > 1
            if not combined and shown_groups != ('stock_fit',):
                points(ax, method, role, 'stock_fit', background=True)
            for group in shown_groups:
                points(ax, method, role, group, background=combined and group in ('stock_fit', 'screened'))
            axes_format(ax, method)
            if col:
                ax.set_ylabel('')
            if row == 0:
                column_title = ('All four spaces' if combined else LABELS[shown_groups[0]]
                                + (' + ZINC' if shown_groups != ('stock_fit',) else ''))
                ax.set_title(column_title,
                             fontsize=13, weight='bold', pad=15)
            ax.text(0.02, 0.97, chr(ord('a') + row * 5 + col), transform=ax.transAxes,
                    ha='left', va='top', fontsize=11, weight='bold')
            if not combined:
                ax.text(0.98, 0.97, f'n = {len(indices[role][shown_groups[0]]):,}',
                        transform=ax.transAxes, ha='right', va='top', fontsize=9,
                        bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'none', 'pad': 2})
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.095, wspace=0.20, hspace=0.30)
    for row, (role, method) in enumerate(row_specs):
        bounds = axes[row, 0].get_position()
        fig.text(0.018, bounds.y0 + bounds.height / 2, f'{role.capitalize()}\n{method}',
                 ha='center', va='center', fontsize=15, weight='bold')
    handles = [Line2D([], [], marker='o', linestyle='', color=COLORS[group], label=LABELS[group]) for group in GROUPS]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.038), ncol=4, frameon=False, fontsize=12)
    fig.suptitle('Four molecular spaces and their overlay in a ZINC-trained reference', fontsize=22, y=0.977)
    fig.text(0.5, 0.014, 'PCA and UMAP fitted on ZINC instock only. Same axes within each method; the unrestricted stock reference is repeated for both roles.',
             ha='center', fontsize=11)
    export(fig, 'combined-five-spaces')

    molecules = read_csv(output / 'molecules.csv')
    distance = np.load(output / 'nearest-stock-pca-distance.npy')
    rows = [{**row, 'pca_1': float(coordinates['PCA'][i, 0]), 'pca_2': float(coordinates['PCA'][i, 1]),
             'umap_1': float(coordinates['UMAP'][i, 0]), 'umap_2': float(coordinates['UMAP'][i, 1]),
             'nearest_stock_pca_distance': float(distance[i])} for i, row in enumerate(molecules)]
    write_csv(output / 'molecular-coordinates.csv', rows, list(rows[0]))
    counts = []
    for role in ('ene', 'diene'):
        for group in GROUPS:
            key = f'{"all" if group == "stock_fit" else role}/{group}'
            counts.append({'role': role, 'space': LABELS[group], **preparation['groups'][key]})
    write_csv(output / 'display-counts.csv', counts, list(counts[0]))
    audit = load(output / 'sampling-audit.json')
    caption = (
        'Single-molecule chemical-space projections of ZINC instock, the P95-truncated screened pool, '
        'the complete final substrate selection and the computational historical reference. Ene and diene '
        'are shown separately. PCA is centered, unwhitened and fitted only on the random ZINC reference '
        'sample; no bit-variance scaling is used. UMAP is fitted only on that reference in its first '
        f'{len(meta["pca_explained_variance_ratios"])} PCA components '
        f'({meta["pca_retained_variance"]:.1%} of stock fingerprint variance). Other molecular graphs '
        'are transformed without refitting. One radius-three, 2048-bit chiral Morgan fingerprint describes '
        'each molecule; ene and diene fingerprints are never concatenated. The same molecular graph uses '
        'the same coordinates in every group. Axes are shared within each method across all panels and '
        'include every displayed point. UMAP uses Euclidean distances in PCA space, not Tanimoto distances. '
        'ZINC source records and screened molecular graphs are sampled uniformly without replacement '
        'using fixed seeds. Sampled ZINC records are deduplicated by canonical molecular graph for fitting '
        'and display; this does not establish uniform sampling over all unique stock graphs. Final selections '
        'and historical role-specific molecules are shown in full. View 1 shows ZINC alone; views 2–4 '
        'overlay the screened, final selected and historical spaces, respectively, on the gray ZINC '
        'reference. View 5 overlays all four spaces. The unrestricted stock reference is repeated in both '
        'role rows of Figure 1. Group membership can overlap. Point counts differ, so raw point density is not a '
        'normalized probability comparison. Two-dimensional proximity, gaps and overlap do not establish '
        'reaction success or complete chemical-space coverage. No inferential uncertainty is plotted. '
        'Separate sampling and reference-distance audits describe representativeness and extrapolation.\n')
    (figure_dir / 'caption.txt').write_text(caption)
    (figure_dir / 'alt-text.txt').write_text(
        'PCA and UMAP scatter plots compare four molecular inventories. Gray shows a random ZINC instock '
        'reference, green the sampled screened pool, orange the complete final selection, and purple the '
        'historical computed molecules. Ene and diene have separate panels with common axes per method. '
        'The combined figure has five columns: stock alone, screened plus stock, selected plus stock, '
        'history plus stock, and all four inventories overlaid. '
        'Its four rows are ene PCA, ene UMAP, diene PCA and diene UMAP.\n')
    lines = ['# DA molecular spaces in a ZINC instock reference', '',
             'Both dimensionality reducers are fitted only on the stock reference sample. '
             'Ene and diene use single-molecule features and are displayed separately in the same reference frame.', '',
             'The combined figure has five columns: ZINC alone, ZINC plus screened pool, ZINC plus '
             'final selection, ZINC plus historical molecules, and all four spaces overlaid. '
             'Rows are ene PCA, ene UMAP, diene PCA and diene UMAP; axis bounds match within each method.', '',
             '![Combined five-space figure](figures/five-space-comparison/combined-five-spaces.png)', '',
             '[Combined PDF](figures/five-space-comparison/combined-five-spaces.pdf) | '
             '[Combined SVG](figures/five-space-comparison/combined-five-spaces.svg)', '',
             '## Inventories and displayed counts', '',
             '| Role | Space | Sample/source rows | Distinct displayed graphs |', '| --- | --- | ---: | ---: |']
    lines += [f'| {r["role"]} | {r["space"]} | {r["records"]:,} | {r["unique_molecules"]:,} |' for r in counts]
    lines += ['', f'The complete stock snapshot has {preparation["populations"]["stock"]["population_records"]:,} records. '
              f'The P95-screened populations contain {preparation["populations"]["ene"]["population_molecules"]:,} ene '
              f'and {preparation["populations"]["diene"]["population_molecules"]:,} diene molecular graphs.', '',
              '## Five figures', '',
              *[f'![{name}](figures/five-space-comparison/{name}.png)\n\n'
                f'[PDF](figures/five-space-comparison/{name}.pdf) | [SVG](figures/five-space-comparison/{name}.svg)\n'
                for name in FIGURES], '',
              '## Method and interpretation', '', caption, '',
              '## Sampling checks', '',
              f'Maximum descriptor KS distance against disjoint audit samples: **{audit["maximum_descriptor_ks_distance"]:.4f}**. '
              f'Maximum standardized mean difference: **{audit["maximum_standardized_mean_difference"]:.4f}**. '
              'Descriptors are heavy-atom count, molecular weight, logP, TPSA, ring count and rotatable bonds. '
              'Rotatable-bond definition: '
              + preparation.get('descriptor_definitions', {}).get('rotatable_bonds', 'RDKit default (historical snapshot)')
              + '.', '',
              'Screened structural-class total-variation distance from the complete population: '
              + ', '.join(f'{role} **{value:.4f}**' for role, value in audit['screened_class_total_variation'].items()) + '.', '',
              audit['interpretation'], '', '[Descriptor checks](sampling-descriptor-audit.csv) | '
              '[Class proportions](sampling-class-audit.csv) | [Reference-distance diagnostics](embedding-metadata.json)', '',
              '## Reproducibility', '',
              '[Molecular coordinates](molecular-coordinates.csv) | [Membership and provenance](memberships.json) | '
              '[Stock PCA model](stock-pca.joblib) | [Stock UMAP model](stock-umap.joblib) | '
              '[Configuration](request.json) | [Input checksums](preparation.json)', '',
              'Models are local joblib artifacts for trusted reuse with the recorded package versions. '
              'The saved training-molecule indices identify every graph used by both reducers. '
              'The current historical source is the eight-publication computational reference with exclusive '
              'earliest-publication attribution and more than 20 substrate pairs per admitted publication.', '',
              'Reproduce from the repository root with the locked analysis chemical-space environment:', '',
              '```bash', 'uv run --project analysis --group chemical-space --locked python -m analysis.literature.molecular_projection prepare configs/da-molecular-projection.toml',
              f'uv run --project analysis --group chemical-space --locked python -m analysis.literature.molecular_projection project {output}',
              f'uv run --project analysis --group chemical-space --locked python -m analysis.literature.molecular_projection render {output}',
              '```', '', 'Use a fresh output directory for preparation. Completed model fits cannot be overwritten.', '',
              'PCA and UMAP transformation contracts: [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), '
              '[UMAP transform](https://umap-learn.readthedocs.io/en/latest/transform.html).', '']
    (output / 'molecular-space-report.md').write_text('\n'.join(lines))
    dump(output / 'figure-quality.json', {
        'DATA_STATUS': 'PROVIDED', 'STYLE_STATUS': 'UNVERIFIED', 'REPRODUCIBILITY_STATUS': 'CODED',
        'EXPORT_STATUS': 'READY', 'INTEGRITY_STATUS': 'PASS_WITH_WARNINGS',
        'warnings': ['Finite random samples do not guarantee complete rare-chemistry coverage.',
                     'Source-record sampling is not uniform sampling over all unique stock graphs.',
                     'UMAP transformation can compress structures far from its reference; consult reference-distance diagnostics.'],
        'axis_limits': {k: [v[0].tolist(), v[1].tolist()] for k, v in limits.items()},
        'all_displayed_points_within_axes': True, 'visual_review_complete': False,
        'claim': 'Descriptive positions of four molecular inventories in one stock-trained coordinate system',
        'renderer_sha256': digest(Path(__file__)),
    })
    dump(output / 'manifest.json', {'files': [{'path': str(p.relative_to(output)), 'sha256': digest(p)}
         for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'manifest.json']})
    print(json.dumps({'report': str(output / 'molecular-space-report.md'), 'counts': counts}, indent=2), flush=True)
