"""Descriptive class proportions and figures for a frozen DA classification."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

COLORS = {'ene': '#356A9A', 'diene': '#197E76', 'other': '#9A9FA5'}
CENTERS = {'CC_double': 'C=C', 'CN_double': 'C=N', 'NN_double': 'N=N', 'CC_triple': 'C≡C',
           'CCCC': 'C=C–C=C', 'CCCN': 'C=C–C=N', 'CCNC': 'C=C–N=C', 'CCNN': 'C=C–N=N',
           'CNCN': 'C=N–C=N', 'CNNC': 'C=N–N=C', 'CNNN': 'C=N–N=N', 'NCCN': 'N=C–C=N',
           'NCNN': 'N=C–N=N', 'NNNN': 'N=N–N=N'}
RINGS = {'acyclic': 'Non-ring bond; no ring endpoint', 'endocyclic': 'Ring bond',
         'exocyclic': 'Non-ring bond; one ring endpoint', 'inter_ring': 'Non-ring bond; two ring endpoints',
         '000': '000 · no core ring bonds', '001': '001 / 100 · one terminal ring bond',
         '010': '010 · central ring bond only', '011': '011 / 110 · central + one terminal',
         '101': '101 · both terminal ring bonds',
         '111': '111 · all three core bonds in rings'}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def proportions(rows: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Use distinct stereoisomer counts, not duplicate source-row weights."""
    if len({row['class_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate class IDs')
    totals: Counter = Counter()
    output = []
    for row in rows:
        if row['role'] not in COLORS or row['role'] == 'other':
            raise ValueError('Unknown substrate role')
        count = int(row['stereoisomers'])
        if count < 0:
            raise ValueError('Negative class count')
        totals[row['role']] += count
        output.append({**row, 'stereoisomers': count})
    if set(totals) != {'ene', 'diene'} or any(n <= 0 for n in totals.values()):
        raise ValueError('Positive totals for both roles are required')
    for row in output:
        row['role_stereoisomers'] = totals[row['role']]
        row['role_fraction'] = row['stereoisomers'] / totals[row['role']]
        row['role_percent'] = 100 * row['role_fraction']
        row['combined_percent'] = 100 * row['stereoisomers'] / sum(totals.values())
    for role in totals:
        if not math.isclose(sum(r['role_percent'] for r in output if r['role'] == role), 100,
                            rel_tol=0, abs_tol=1e-10):
            raise ValueError('Within-role proportions do not conserve 100%')
    return output, dict(totals)


def ranked(rows: list[dict], role: str) -> list[dict]:
    return sorted((r for r in rows if r['role'] == role and r['stereoisomers'] > 0),
                  key=lambda r: (-r['stereoisomers'], r['class_id']))


def top_groups(rows: list[dict], role: str, limit: int = 12) -> list[dict]:
    if limit < 1:
        raise ValueError('limit must be positive')
    values = ranked(rows, role)
    result = [dict(r, grouped_other=False) for r in values[:limit]]
    rest = values[limit:]
    if rest:
        result.append({'class_id': f'Other {len(rest)} classes', 'role': role,
                       'stereoisomers': sum(r['stereoisomers'] for r in rest),
                       'role_percent': sum(r['role_percent'] for r in rest), 'grouped_other': True})
    return result


def _pct(value: float) -> str:
    if value == 0:
        return '0%'
    if value < .001:
        return '<0.001%'
    return f'{value:.3f}%' if value < 1 else f'{value:.2f}%'


def _label(row: dict) -> str:
    if row.get('grouped_other'):
        return row['class_id']
    values = ','.join(map(str, json.loads(row['substitution_counts'])))
    ring = row['ring_topology']
    return f'{CENTERS[row["center_type"]]} | ({values}) | {"R" if row["role"] == "diene" else ""}{ring}'


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(classification: Path, output: Path) -> dict:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import PercentFormatter

    classification, output = classification.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Figure output must be empty')
    source = classification / 'class-counts.csv'
    with source.open(newline='') as stream:
        input_rows = list(csv.DictReader(stream))
    metadata = json.loads((classification / 'classification.json').read_text())
    if metadata['status'] != 'succeeded' or sha256(source) != metadata['outputs']['class-counts.csv']['sha256']:
        raise ValueError('Input must match the completed classification')
    rows, totals = proportions(input_rows)
    if len(rows) != metadata['theoretical_classes']:
        raise ValueError('The complete primary catalog is required, including empty cells')
    for role, total in totals.items():
        if total != metadata['roles'][role]['classified_stereoisomers']:
            raise ValueError('Classification role total mismatch')
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.facecolor': 'white'})
    _csv(output / 'class-proportions.csv', rows)
    _csv(output / 'nonempty-class-proportions.csv', [r for role in totals for r in ranked(rows, role)])
    marginal = []
    for role, total in totals.items():
        for feature in ['center_type', 'substitution_total', 'ring_topology']:
            counts: Counter[str] = Counter()
            for row in rows:
                if row['role'] == role:
                    counts[row[feature]] += row['stereoisomers']
            for value, count in sorted(counts.items()):
                marginal.append({'role': role, 'feature': feature, 'value': value,
                                 'stereoisomers': count, 'role_percent': 100 * count / total})
    _csv(output / 'structural-feature-proportions.csv', marginal)
    layouts = []

    def save(fig: Any, name: str, *, pdf: Any=None) -> None:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = fig.bbox
        clipped = []
        texts = []
        inactive_ticks: set[int] = set()
        for axis in fig.axes:
            for direction, limits in [(axis.xaxis, sorted(axis.get_xlim())),
                                      (axis.yaxis, sorted(axis.get_ylim()))]:
                for tick in direction.get_major_ticks():
                    if not limits[0] <= tick.get_loc() <= limits[1]:
                        inactive_ticks.update((id(tick.label1), id(tick.label2)))
        for artist in fig.findobj(matplotlib.text.Text):
            if artist.get_visible() and artist.get_text() and id(artist) not in inactive_ticks:
                bounds = artist.get_window_extent(renderer)
                if bounds.width and bounds.height:
                    texts.append(artist.get_text())
                    if bounds.x0 < bbox.x0 - 1 or bounds.y0 < bbox.y0 - 1 or bounds.x1 > bbox.x1 + 1 or bounds.y1 > bbox.y1 + 1:
                        clipped.append(artist.get_text())
        if clipped:
            raise ValueError(f'Figure text is clipped: {name}: {clipped}')
        for ext in ['png', 'svg', 'pdf']:
            fig.savefig(output / f'{name}.{ext}', dpi=240)
        if pdf is not None:
            pdf.savefig(fig)
        layouts.append({'figure': name, 'figure_inches': list(fig.get_size_inches()),
                        'visible_text_elements': len(texts), 'clipped_text': clipped,
                        'axis_bounds': [list(ax.get_position().bounds) for ax in fig.axes]})
        plt.close(fig)

    def bars(ax: Any, data: list[dict], role: str, *, full: bool = False, maximum: float | None = None) -> None:
        values = [r['role_percent'] for r in data]
        labels = [_label(r) for r in data]
        ax.barh(range(len(data)), values,
                color=[COLORS['other'] if r.get('grouped_other') else COLORS[role] for r in data], height=.72)
        ax.set_yticks(range(len(data)), labels, fontsize=9 if full else 10)
        ax.invert_yaxis()
        limit = maximum if maximum is not None else max(values)
        ax.set_xlim(0, max(limit * 1.3, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xlabel(f'Share of all {role} stereoisomers (%)')
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=.14)
        for i, row in enumerate(data):
            ax.text(row['role_percent'] + max(limit * .015, .005), i, _pct(row['role_percent']),
                    va='center', fontsize=8.8 if full else 10)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0, pad=8)

    top = []
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.8))
    shared_maximum = max(r['role_percent'] for role in ['ene', 'diene'] for r in top_groups(rows, role))
    for panel, (role, ax) in enumerate(zip(['ene', 'diene'], axes, strict=True)):
        data = top_groups(rows, role)
        for item in data:
            top.append({'role': role, 'label': _label(item), 'stereoisomers': item['stereoisomers'],
                        'role_percent': item['role_percent'], 'grouped_other': item['grouped_other']})
        bars(ax, data, role, maximum=shared_maximum)
        ax.set_title(f'{chr(97+panel)}  {role.capitalize()} · N = {totals[role]:,}', loc='left', fontsize=13, weight='bold', pad=18)
    fig.subplots_adjust(left=.22, right=.975, bottom=.17, top=.84, wspace=.95)
    fig.suptitle('Primary structural class proportions', fontsize=19, y=.96)
    fig.text(.5, .905, 'Twelve most abundant classes per role; remaining classes pooled in gray', ha='center', fontsize=12)
    fig.text(.5, .055, 'Labels: reaction center | substitution vector | ring topology. Diene R bits: 1 = ring bond, 0 = non-ring bond.', ha='center', fontsize=10)
    save(fig, 'primary-class-proportions-summary')
    _csv(output / 'summary-plotted-data.csv', top)

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.5))
    for i, role in enumerate(['ene', 'diene']):
        for j, feature in enumerate(['center_type', 'substitution_total', 'ring_topology']):
            ax = axes[i, j]
            data = [r for r in marginal if r['role'] == role and r['feature'] == feature]
            if feature == 'substitution_total':
                data.sort(key=lambda r: int(r['value']))
            else:
                data.sort(key=lambda r: -r['stereoisomers'])
            labels = [(CENTERS[r['value']] if feature == 'center_type' else
                       (RINGS[r['value']] if feature == 'ring_topology' else r['value'])) for r in data]
            values = [r['role_percent'] for r in data]
            ax.barh(range(len(data)), values, color=COLORS[role], height=.66)
            ax.set_yticks(range(len(data)), labels, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ax.set_xlabel('Within-role share (%)')
            ax.spines['left'].set_visible(False)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', alpha=.12)
            ax.set_axisbelow(True)
            for k, value in enumerate(values):
                ax.text(value-1.5 if value > 70 else value+1, k, _pct(value), va='center',
                        ha='right' if value > 70 else 'left', color='white' if value > 70 else '#222222', fontsize=9)
            title = ['Reaction center', 'Core-external connection count', 'Reaction-site ring topology'][j]
            ax.set_title(f'{chr(97+i*3+j)}  {role.capitalize()}: {title}', loc='left', fontsize=12, weight='bold', pad=15)
    fig.subplots_adjust(left=.07, right=.985, bottom=.12, top=.85, wspace=.9, hspace=.48)
    fig.suptitle('Structural feature distributions in the complete screened pools', fontsize=19, y=.96)
    fig.text(.5, .905, f'Ene N = {totals["ene"]:,}  |  Diene N = {totals["diene"]:,}; distinct stereoisomers retained', ha='center', fontsize=12)
    fig.text(.5, .035, 'Connection counts include ring continuations. Ring masks describe bonds, not aromaticity or DA reactivity.', ha='center', fontsize=11)
    save(fig, 'structural-feature-proportions')

    # Point/line prevalence curves expose the small classes without log-bar baselines.
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), sharey=True)
    rank_rows = []
    smallest = min(r['role_percent'] for r in rows if r['stereoisomers'])
    for panel, (role, ax) in enumerate(zip(['ene', 'diene'], axes, strict=True)):
        data = ranked(rows, role)
        values = [r['role_percent'] for r in data]
        ax.plot(range(1, len(data)+1), values, color=COLORS[role], linewidth=1.3,
                marker='o', markersize=3)
        ax.set_yscale('log')
        ax.set_ylim(smallest*.6, 100)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}%'))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_xlim(.5, len(data)+.5)
        ax.set_xlabel('Class rank (descending abundance)')
        ax.set_title(f'{chr(97+panel)}  {role.capitalize()}: all {len(data)} occupied classes',
                     loc='left', fontsize=12, weight='bold', pad=12)
        ax.grid(axis='y', which='major', alpha=.18)
        for rank, row in enumerate(data, 1):
            rank_rows.append({'role': role, 'rank': rank, 'class_id': row['class_id'],
                              'stereoisomers': row['stereoisomers'], 'role_percent': row['role_percent']})
    axes[0].set_ylabel('Within-role share (%, logarithmic axis)')
    fig.subplots_adjust(left=.13, right=.98, bottom=.20, top=.81, wspace=.20)
    fig.suptitle('The complete class distribution has a long low-abundance tail', y=.96, fontsize=16)
    fig.text(.5, .06, 'All nonempty classes are retained. Zero-count theoretical cells are included in the CSV table.',
             ha='center', fontsize=10)
    save(fig, 'all-class-rank-abundance')
    _csv(output / 'ranked-class-proportions.csv', rank_rows)

    # Complete occupied-class figures use a common within-role scale across pages.
    complete_pages = []
    with PdfPages(output / 'all-primary-class-proportions.pdf') as pdf:
        for role in ['ene', 'diene']:
            data = ranked(rows, role)
            chunk = 51 if role == 'diene' else len(data)
            for start in range(0, len(data), chunk):
                page = data[start:start+chunk]
                number = start // chunk + 1
                fig, ax = plt.subplots(figsize=(12.5, max(9, len(page)*.245+2.0)))
                bars(ax, page, role, full=True, maximum=data[0]['role_percent'])
                fig.text(.37, .925, f'{role.capitalize()} primary classes · ranks {start+1}–{start+len(page)} of {len(data)}',
                         fontsize=15, weight='bold')
                fig.subplots_adjust(left=.37, right=.97, top=.88, bottom=.11)
                fig.text(.37, .96, f'N = {totals[role]:,}; all percentages use the full role pool', fontsize=11)
                fig.text(.37, .035, 'Center | substitution vector | ring topology; all occupied classes shown across pages.', fontsize=9)
                name = f'{role}-all-primary-classes-{number:02}'
                save(fig, name, pdf=pdf)
                complete_pages.append({'figure': name, 'role': role, 'start_rank': start+1,
                                       'classes': len(page)})
    specification = {'DATA_STATUS': 'PROVIDED', 'STYLE_STATUS': 'ESTIMATED',
        'REPRODUCIBILITY_STATUS': 'CODED', 'EXPORT_STATUS': 'READY', 'INTEGRITY_STATUS': 'PASS',
        'message': 'Measure structural class imbalance separately in the complete ene and diene stereoisomer pools.',
        'unit': 'Distinct admitted stereoisomer; not source rows, connectivities or reaction pairs',
        'denominators': totals, 'primary_classes_mutually_exclusive': True,
        'zero_cells_in_table': True, 'occupied_classes_plotted': {r:len(ranked(rows,r)) for r in totals},
        'summary_rule': 'Top 12 per role plus explicit remaining-class sum',
        'complete_pages': complete_pages, 'colors': COLORS,
        'uncertainty': 'None: descriptive complete census of the fixed screened snapshot; no inferential sampling model.',
        'source': str(source), 'source_sha256': sha256(source),
        'metadata_sha256': sha256(classification/'classification.json'),
        'plot_code': str(Path(__file__)), 'plot_code_sha256': sha256(Path(__file__)),
        'versions': {'matplotlib': matplotlib.__version__},
        'no_screening_sampling_or_fingerprint_changes': True}
    (output/'figure-specification.json').write_text(json.dumps(specification, indent=2)+'\n')
    (output/'text-layout-audit.json').write_text(json.dumps(layouts, indent=2)+'\n')
    caption = f'''# Captions and alternative text

## Primary class summary

Horizontal bars show the 12 most abundant primary classes separately for ene (N = {totals['ene']:,}) and diene (N = {totals['diene']:,}). The gray bar sums all remaining occupied classes within that role. Each percentage uses the entire corresponding role pool. Labels give the reacting atom/bond types, core-external non-H neighbor vector, and ring topology. For diene, ring bits indicate membership of the three ordered core bonds, with reverse masks merged. Counts refer to distinct specified stereoisomers; duplicate source rows are not weights.

Alt text: Two ranked horizontal bar charts show the dominant structural classes and a grouped long tail separately for ene and diene. Exact within-role percentages are written next to bars.

## Structural feature overview

Six panels show marginal distributions of center type, core-external connection count and ring topology, with ene in the top row and diene in the bottom row. Each panel sums to 100% within its role. Ring continuations contribute to connection counts. These structural matches are not evidence of successful DA reactivity.

Alt text: A two-row overview compares the reaction-center, substitution-connection and ring-bond distributions of the complete ene and diene pools using labeled percentage bars.

## Complete primary class distributions

All occupied classes are plotted in ranked order across {len(complete_pages)} pages. Every page retains the full-role denominator and a shared horizontal scale within that role. Nonzero percentages smaller than 0.001% are labeled as such; exact values and counts are available in the table. Empty theoretical cells appear only in the complete proportion CSV.

Alt text: {len(complete_pages)} pages of horizontal bars enumerate every occupied structural class, including small classes that are grouped in the summary figure.

## Rank-abundance distribution

Every nonempty class is plotted at its descending abundance rank using its full-role percentage. The shared vertical axis is logarithmic so rare nonzero classes remain distinguishable. Zero cells are retained in the proportion table and omitted from the log plot. Alt text: Two point-and-line curves show all {len(ranked(rows, 'ene'))} ene and {len(ranked(rows, 'diene'))} diene classes, from their largest shares down to very small classes on a labeled logarithmic percentage axis.

No error bars or confidence intervals are shown: these are descriptive counts of the complete fixed snapshot, with no inferential sampling model. No chemical reaction-rate, novelty or representativeness claim is implied. Styling is generic and not verified against any journal guideline.
'''
    (output/'captions-and-alt-text.md').write_text(caption)
    claims = []
    for role in totals:
        ordered = ranked(rows, role)
        claims.append({'claim_id': role+'_largest_class', 'claim': f'{ordered[0]["class_id"]} is the largest class in the {role} pool.',
                       'percent': ordered[0]['role_percent'], 'count': ordered[0]['stereoisomers'],
                       'evidence': 'class-proportions.csv', 'visible_in': 'primary-class-proportions-summary.png'})
    (output/'visual-claim-ledger.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in claims))
    summary_rows=[]
    for role in totals:
        ordered = ranked(rows, role)
        summary_rows.append(f"| {role} | {totals[role]:,} | {len(ordered)} | `{ordered[0]['class_id']}` | {ordered[0]['role_percent']:.2f}% | {sum(r['role_percent'] for r in ordered[:12]):.2f}% |")
    report = f'''# Structural class proportion distributions

Percentages use all distinct admitted stereoisomers within each role: ene N = {totals['ene']:,}; diene N = {totals['diene']:,}. Source duplicates are not weights. Different stereoisomers remain independent observations in this inventory census.

| Role | Stereoisomers | Occupied classes | Largest class | Largest share | Top 12 share |
| --- | ---: | ---: | --- | ---: | ---: |
{chr(10).join(summary_rows)}

## Primary class overview

![Twelve largest classes and explicit remaining classes](primary-class-proportions-summary.png)

[PDF](primary-class-proportions-summary.pdf) · [SVG](primary-class-proportions-summary.svg)

## Structural feature overview

![Center type, substitution count and ring topology](structural-feature-proportions.png)

[PDF](structural-feature-proportions.pdf) · [SVG](structural-feature-proportions.svg)

## Every primary class and exact proportions

![Every nonempty class on a logarithmic percentage axis](all-class-rank-abundance.png)

- [Rank-abundance PDF](all-class-rank-abundance.pdf)
- [Rank-to-class lookup](ranked-class-proportions.csv)
- [All occupied classes, {len(complete_pages)}-page PDF](all-primary-class-proportions.pdf)
- [All {len(rows)} theoretical cells, including zero shares](class-proportions.csv)
- [All {sum(r['stereoisomers'] > 0 for r in rows)} occupied classes](nonempty-class-proportions.csv)
- [Structural feature proportions](structural-feature-proportions.csv)
- [Data plotted in the summary](summary-plotted-data.csv)
- [Caption, label definitions and alternative text](captions-and-alt-text.md)

The full proportion table includes both `role_percent` (the plotted within-role denominator) and `combined_percent` (all ene plus diene stereoisomers); these denominators must not be mixed. Auxiliary functional labels are not treated as mutually exclusive classes. No new screening, clustering, quotas, or stereoisomer merging is performed.

Labels use center type, external-neighbor count vector, and ring topology. Counts include ring-continuation connections. Diene masks describe core bonds (1 = ring bond, 0 = non-ring bond), with 001 and 100 merged. Aromatic atom status and actual DA reactivity are separate from ring membership. Complete source definitions remain in [{classification.name}]({classification/'structural-classification-report.md'}).

These figures are descriptive complete-snapshot counts. There are no statistical tests, confidence intervals or error bars. The dataset is not a random census of all synthetically accessible DA substrates.
'''
    (output/'distribution-report.md').write_text(report)
    shutil.copy2(Path(__file__), output/'figure-code.py')
    return specification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classification', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.classification, args.out), indent=2))


if __name__ == '__main__':
    main()
