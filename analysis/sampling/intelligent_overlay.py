"""Overlay the three intelligent curves from an existing checksummed report."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
import numpy as np
from matplotlib.ticker import (  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    FixedLocator,
    NullLocator,
    ScalarFormatter,
)

from .publication_curves import INK, export
from .replay_sampling_panels import SPACES, sha, write_csv


def build(report: Path, output: Path, cohort: str = 'latest') -> dict:
    source = report / f'figures/{cohort}-curves/curve-data.csv'
    inventory = dict(line.split('  ', 1)[::-1] for line in (report / 'SHA256SUMS').read_text().splitlines())
    if sha(source) != inventory[source.relative_to(report).as_posix()]:
        raise ValueError('Source curve table differs from the published inventory')
    with source.open(newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if r['variant'] == 'intelligent']
    if {r['space'] for r in rows} != set(SPACES):
        raise ValueError('All three intelligent sampling spaces are required')
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'curve-data.csv', rows)
    colors = ['#008775', '#5779AE', '#C58650']
    style = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
             'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
             'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK,
             'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .7,
             'svg.fonttype': 'none', 'pdf.fonttype': 42, 'legend.frameon': False}
    endpoints = []
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(7.2, 4.7))
        fig.subplots_adjust(left=.12, right=.965, bottom=.22, top=.84)
        for index, ((space, label), color) in enumerate(zip(SPACES.items(), colors, strict=True)):
            local = [r for r in rows if r['space'] == space]
            x = np.array([float(r['cost']) / 1000 for r in local])
            y = np.array([float(r['mean']) for r in local])
            sd = np.array([float(r['sd']) if r['sd'] else np.nan for r in local])
            n = np.array([int(r['n_seeds']) for r in local])
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(y > 0)
                    and np.all(np.diff(x) > 0) and np.all((n >= 1) & (n <= 5))):
                raise ValueError(f'Invalid published curve values: {space}')
            ax.step(x, np.where(n < 5, y, np.nan), where='post', color=color, linestyle=':', linewidth=1.7)
            ax.step(x, np.where(n == 5, y, np.nan), where='post', color=color, linewidth=1.8,
                    label=f'{chr(97 + index)}  {label}')
            ax.fill_between(x, y - sd, y + sd, where=n >= 2, step='post', color=color, alpha=.13, linewidth=0)
            ax.plot(x[-1], y[-1], 'o', color=color, markersize=3.5)
            endpoints.append({'space': space, 'cost_core_hours': float(local[-1]['cost']),
                              'mean_mae': float(y[-1]), 'n_seeds': int(n[-1])})
        ax.set_yscale('log')
        ax.set_ylim(.35, 9)
        ax.set_xlim(0, max(r['cost_core_hours'] for r in endpoints) / 1000 * 1.025)
        ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
        ax.yaxis.set_major_locator(FixedLocator([.5, 1, 2, 4, 8]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(direction='out', length=3, width=.7)
        ax.set_xlabel('Cumulative sampling CPU cost (1,000 core-hours)', labelpad=7)
        ax.set_ylabel(r'GT MAE (kcal mol$^{-1}$)', labelpad=7)
        ax.legend(loc='upper right', fontsize=8, handlelength=2.5, labelspacing=.7)
        fig.text(.12, .94, 'Intelligent sampling across three data spaces', fontsize=12)
        policy = 'English intelligent policy' if cohort == 'latest' else 'Historical intelligent policy (with recovery)'
        fig.text(.12, .89, policy, fontsize=8.5, color='#626876')
        fig.text(.12, .09, 'Mean ± SD; solid: five seeds, dotted: fewer than five. Logarithmic MAE axis.', fontsize=7)
        fig.text(.12, .045, 'Known CPU cost includes failed calculations and retries; no extrapolation.', fontsize=7, color='#626876')
        export(fig, output / 'intelligent-three-space-overlay')
        plt.close(fig)
    caption = (
        f'{policy}: the intelligent sampling curves from panels a, b and c overlaid on shared axes. '
        'Curve values are copied exactly from the published curve table; no resampling, smoothing, '
        'normalization or extrapolation is applied. The linear x-axis is cumulative known CPU core-hours '
        'divided by 1000; the y-axis displays GT MAE logarithmically. Arithmetic means and sample SD '
        'use the original MAE scale. Solid segments contain five seeds; dotted segments contain fewer; '
        'bands require at least two. Each curve ends at its own observed full-pool cost. All spaces '
        'use the same 3,252 GT evaluation paths. Costs include initialization, failed calculations and retries, '
        'sum known contributions when CPU timing is missing, and exclude SAR training and agent overhead.\n')
    (output / 'figure-caption.txt').write_text(caption)
    audit = {'source_sha256': sha(source), 'source_inventory_sha256': sha(report / 'SHA256SUMS'),
             'source_table': str(source.resolve()), 'cohort': cohort, 'source_rows_copied': len(rows),
             'script_sha256': sha(Path(__file__)), 'endpoints': endpoints,
             'figure_contract': {'purpose': 'Compare observed intelligent sampling cost-efficiency across spaces.',
                                 'backend': 'Python / Matplotlib', 'canvas_inches': [7.2, 4.7],
                                 'preserve': 'Published means, SD, seed coverage, and absolute cost domains.'}}
    (output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--cohort', choices=('latest', 'historical'), default='latest')
    args = parser.parse_args()
    print(json.dumps(build(args.report_dir.resolve(), args.out_dir.resolve(), args.cohort), indent=2))


if __name__ == '__main__':
    main()
