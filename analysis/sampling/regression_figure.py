"""Standalone rendering of verified regression/intelligent sampling comparison tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

INK = '#292D3E'

LABELS = {
    "neves-regression-rbmal": ("BEE / RBMAL", "#7b4fa3"),
    "minot-regression-bald": ("XGBoost / continuous BALD", "#2879a7"),
    "souza-regression-kb": ("RF / grouped KB", "#b77526"),
    "chemprop-cgr-bald": ("Chemprop CGR / continuous BALD", "#26866a"),
    "chemprop-cgr-kb": ("Chemprop CGR / grouped KB", "#bb4d62"),
}


def aggregate(series: list[list[dict]], field: str, metric: str) -> list[dict]:
    """Use the latest affordable checkpoint within all seeds' observed support."""
    import numpy as np

    xs = [np.array([float(r[field]) for r in seed]) for seed in series]
    if any(len(x) == 0 or not np.isfinite(x).all() or (np.diff(x) <= 0).any() for x in xs):
        raise ValueError("Trajectory budgets must be finite and strictly increasing")
    lower, upper = max(x[0] for x in xs), min(x[-1] for x in xs)
    if lower > upper:
        raise ValueError("Seed trajectories have no common observed support")
    grid = sorted({float(v) for x in xs for v in x if lower <= v <= upper})
    out = []
    for budget in grid:
        values = [float(seed[int(np.searchsorted(x, budget, side="right")) - 1][metric])
                  for seed, x in zip(series, xs, strict=True)]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite trajectory metric")
        out.append({"budget_field": field, "metric": metric, "budget": budget,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)) if len(values) > 1 else "",
                    "n_seeds": len(values)})
    return out


def export(fig, stem: Path) -> None:
    for extension in ('png', 'svg', 'pdf', 'tiff'):
        options = {'pil_kwargs': {'compression': 'tiff_lzw'}} if extension == 'tiff' else {}
        fig.savefig(stem.with_suffix('.'+extension), dpi=600, facecolor='white', **options)


def draw(curves: list[dict], output: Path, config: dict) -> None:
    variants = config['variants']
    strategy_sources = config['strategy_sources']
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    style = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
             'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
             'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK,
             'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .7,
             'svg.fonttype': 'none', 'pdf.fonttype': 42, 'legend.frameon': False}
    colors = ['#9473B4', '#7884B4', '#6193A3', '#C58964', '#008775']
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(10.5, 4.7))
        fig.subplots_adjust(left=.0823, right=.662, bottom=.16, top=.84)
        for variant, color in zip(variants, colors, strict=True):
            local = [r for r in curves if r['variant'] == variant]
            x = np.array([r['budget'] / 1000 for r in local])
            y = np.array([r['mean'] for r in local])
            sd = np.array([r['sd'] for r in local])
            if not (np.isfinite(y-sd).all() and ((y-sd) > 0).all()):
                raise ValueError('Logarithmic axis requires positive means and SD lower bounds')
            if (y-sd).min() < .35 or (y+sd).max() > 9:
                raise ValueError('Requested display limits would clip uncertainty bands')
            label = ('RxnResid / Intelligent sampling\nThis work' if variant == 'intelligent' else
                     config['labels'][variant] + '\n' + strategy_sources[variant]['legend'])
            ax.step(x, y, where='post', color=color, lw=1.8 if variant == 'intelligent' else 1.25,
                    linestyle='-', label=label)
            ax.fill_between(x, y-sd, y+sd, step='post', color=color, alpha=.12, lw=0)
            ax.plot(x[-1], y[-1], 'o', color=color, markersize=2.8)
        ax.axhline(1.0, color='#69707B', linestyle=(0, (4, 3)), linewidth=.8, zorder=1)
        ax.text(.985, 1.04, 'GT MAE = 1', transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=7, color='#55596A')
        ax.set_yscale('log')
        ax.set_ylim(.35, 9)
        ax.set_xlim(0, max(r['budget'] for r in curves) / 1000 * 1.025)
        ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
        ax.yaxis.set_major_locator(FixedLocator([.5, 1, 2, 4, 8]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(direction='out', length=3, width=.7)
        ax.set_xlabel('Cumulative sampling CPU cost (1,000 core-hours)', labelpad=7)
        ax.set_ylabel(r'GT MAE (kcal mol$^{-1}$)', labelpad=7)
        fig.legend(*ax.get_legend_handles_labels(), loc='upper left',
                   bbox_to_anchor=(.69, .84), fontsize=8, handlelength=2.8,
                   labelspacing=1.0, borderaxespad=0, title='Strategy source', title_fontsize=8.5)
        fig.text(.0823, .94, 'GT error versus sampling cost', fontsize=12)
        fig.text(.0823, .89, 'Baselines: RitS zero-shot  |  Intelligent: DPA fine-tuned RitS',
                 fontsize=8.5, color='#626876')
        export(fig, output / 'gt-error-vs-sampling-cost')
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.package.resolve()
    for name in ('data/checkpoints.csv', 'data/curve-data.csv', 'figure-config.json'):
        expected = json.loads((root / 'manifest.json').read_text())['files'][name]
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Input checksum mismatch: {name}')
    with (root / 'data/checkpoints.csv').open() as handle:
        points = list(csv.DictReader(handle))
    with (root / 'data/curve-data.csv').open() as handle:
        frozen = list(csv.DictReader(handle))
    config = json.loads((root / 'figure-config.json').read_text())
    curves = []
    for variant in config['variants']:
        local = [p for p in points if p['variant'] == variant]
        series = [sorted([p for p in local if int(p['seed']) == seed],
                         key=lambda r: int(r['round_index'])) for seed in range(5)]
        if any([int(p['round_index']) for p in seed] != list(range(40)) for seed in series):
            raise ValueError('Expected five complete 40-checkpoint trajectories per method')
        aligned = [[{**p, 'cost': round(float(p['cost']), 6)} for p in seed] for seed in series]
        curves.extend({'variant': variant, 'space': local[0]['space'], **r}
                      for r in aggregate(aligned, 'cost', 'mae'))
    if len(curves) != len(frozen):
        raise ValueError('Aggregate coverage mismatch')
    for actual, saved in zip(curves, frozen, strict=True):
        for key in actual:
            if key in ('budget', 'mean', 'sd', 'n_seeds'):
                if not np.isclose(float(actual[key]), float(saved[key]), rtol=0, atol=1e-12):
                    raise ValueError(f'Aggregate mismatch: {key}')
            elif actual[key] != saved[key]:
                raise ValueError(f'Aggregate identity mismatch: {key}')
    args.out_dir.mkdir(parents=True, exist_ok=False)
    draw(curves, args.out_dir, config)
    print(json.dumps({'status': 'rendered', 'checkpoints': len(points), 'aggregate_points': len(curves)}))


if __name__ == '__main__':
    main()
