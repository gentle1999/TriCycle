"""Render separate chemical-dimension bars and differences from the screened pool."""

from __future__ import annotations

import string
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .class_distributions import CENTERS
from .molecular_projection import digest, read_csv
from .pair_space_report import save_figure
from .projections import dump, load
from .substrate_marginals import DIMENSIONS, FUNCTIONAL, GROUPS, UNASSIGNED

COLORS = {'screened': '#009E73', 'selected': '#D89000', 'history': '#8064A2'}
NAMES = {'screened': 'Screened pool (reference)', 'selected': 'Final sample', 'history': 'Historical substrates'}
TITLES = {'center_type': 'Site atom / bond types', 'substitution_total': 'Core-external\nheavy-atom connections',
          'extra_substitution_total': 'Non-ring substituent\nconnections', 'ring_bonds': 'Ring bonds in the core',
          'aromatic_core': 'Any aromatic atom\nin the core', 'local_functional_tags': 'Groups directly\nattached to the core'}
FUNCTION_LABELS = {'carbonyl': 'Carbonyl', 'nitrile': 'Cyano', 'nitro': 'Nitro', 'sulfonyl': 'Sulfonyl',
                   'oxygen_attached': 'O attached', 'nitrogen_attached': 'N attached',
                   'sulfur_attached': 'S attached', 'halogen_attached': 'F / Cl attached',
                   'aromatic_attached': 'Aromatic attached'}


def category_order(rows: list[dict], role: str, dimension: str) -> list[str]:
    found = {r['category'] for r in rows if r['role'] == role and r['dimension'] == dimension}
    found.discard(UNASSIGNED)
    if dimension == 'local_functional_tags':
        order = list(FUNCTIONAL)
    elif dimension.endswith('total') or dimension == 'ring_bonds':
        order = sorted(found, key=int)
    elif dimension == 'aromatic_core':
        order = [x for x in ('No', 'Yes') if x in found]
    else:
        order = sorted(found)
    return order + [UNASSIGNED]


def draw(rows: list[dict], preparation: dict, output: Path, *, difference: bool) -> None:
    fig, axes = plt.subplots(2, 6, figsize=(30, 15))
    fig.subplots_adjust(left=.045, right=.985, top=.80, bottom=.19, hspace=.90, wspace=.29)
    displayed_groups = ('selected', 'history') if difference else GROUPS
    values = {(r['role'], r['dimension'], r['category'], r['group']):
              float(r['difference_pp'] if difference else r['fraction']) * (1 if difference else 100)
              for r in rows}
    for ri, role in enumerate(('ene', 'diene')):
        for di, dimension in enumerate(DIMENSIONS):
            ax = axes[ri, di]
            cats = category_order(rows, role, dimension)
            positions = np.arange(len(cats))
            width = .76 / len(displayed_groups)
            for gi, group in enumerate(displayed_groups):
                heights = [values.get((role, dimension, category, group), 0) for category in cats]
                bars = ax.bar(positions + (gi - (len(displayed_groups) - 1) / 2) * width,
                              heights, width=width, color=COLORS[group], linewidth=0, zorder=3)
                bars[-1].set_hatch('///')
                bars[-1].set_edgecolor('#ffffff')
            labels = [CENTERS.get(c, FUNCTION_LABELS.get(c, c)) for c in cats]
            ax.set_xticks(positions, labels)
            rotate = 55 if dimension in ('center_type', 'local_functional_tags') else 0
            plt.setp(ax.get_xticklabels(), rotation=rotate, ha='right' if rotate else 'center', fontsize=9)
            ax.set_title(f'{role.capitalize()} · {TITLES[dimension]}', fontsize=12, pad=16)
            ax.text(-.08, 1.075, string.ascii_lowercase[ri * 6 + di], transform=ax.transAxes,
                    fontsize=15, weight='bold')
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e8e8e8', linewidth=.7)
            if difference:
                ax.axhline(0, color='#555555', linewidth=.9, zorder=2)
                ax.set_ylabel('Difference from pool (pp)' if di == 0 else '', fontsize=11)
            else:
                ax.set_ylim(0, 105)
                ax.yaxis.set_major_formatter(PercentFormatter(100))
                ax.set_ylabel('Share of all role substrates' if di == 0 else '', fontsize=11)
            if dimension == 'substitution_total':
                ax.set_xlabel('Includes ring continuations', fontsize=10)
            elif dimension == 'extra_substitution_total':
                ax.set_xlabel('Excludes core-external\nring bonds', fontsize=10)
            elif dimension == 'local_functional_tags':
                ax.set_xlabel('Nonexclusive motif presence', fontsize=10)
    title = ('Chemical category shifts relative to the screened pool' if difference else
             'Substrate composition by separate chemical dimensions')
    fig.suptitle(title, fontsize=22, y=.975)
    fig.text(.5, .935, 'Complete P95-screened pool as reference  |  One vote per unique isomeric substrate within each role',
             ha='center', fontsize=13)
    fig.legend([Patch(facecolor=COLORS[g]) for g in displayed_groups], [NAMES[g] for g in displayed_groups],
               loc='upper center', bbox_to_anchor=(.5, .915), ncol=len(displayed_groups), frameon=False, fontsize=12)
    sizes = []
    for role in ('ene', 'diene'):
        t = preparation['totals'][role]
        assigned = preparation['historical_classification_status'][role]['classified']
        sizes.append(f'{role}: pool {t["screened"]:,}; final {t["selected"]:,}; history {t["history"]:,} '
                     f'({assigned:,} uniquely classified)')
    fig.text(.5, .865, '    |    '.join(sizes), ha='center', fontsize=11)
    fig.text(.5, .025,
             'Each panel shows one dimension; no cross-product categories. Hatched Unassigned bars retain historical substrates without a unique supported site.\n'
             'Direct connections count non-H neighbors of core atoms. Functional-group categories can overlap; their percentages need not sum to 100%.\n'
             'All historical molecules remain in every denominator. Supported site annotations do not identify a historical reacting center.',
             ha='center', fontsize=11, linespacing=1.8)
    name = 'chemical-dimensions-vs-pool' if difference else 'chemical-dimensions-comparison'
    save_figure(fig, output / 'figures' / name)


def render(output: Path) -> None:
    prep = load(output / 'preparation.json')
    for name, expected in prep['files'].items():
        if digest(output / name) != expected:
            raise ValueError(f'Prepared input changed: {name}')
    rows = read_csv(output / 'dimension-comparison.csv')
    (output / 'figures').mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    draw(rows, prep, output, difference=False)
    draw(rows, prep, output, difference=True)
    definitions = {
        'center_type': 'Ordered core element/bond pattern, canonicalized under reversal; no substitution or ring dimensions combined.',
        'substitution_total': 'Total direct non-H neighbor connections from core atoms to outside the core, including ring continuations and non-single bonds.',
        'extra_substitution_total': 'The same direct connections excluding ring bonds; an unsubstituted cyclohexene has total 2 and extra 0.',
        'ring_bonds': 'Number of core bonds belonging to any ring (ene 0-1, diene 0-3); not ring size or number of rings.',
        'aromatic_core': 'At least one core atom is aromatic in the original molecular graph; does not mean the whole molecule is aromatic.',
        'local_functional_tags': 'Existing site-anchored functional SMARTS, counted once per substrate per tag; overlapping categories. O/N/S tags mean direct atom attachment.',
        'Unassigned': 'Frozen classifier cannot assign one role-exclusive structural site. Includes absent supported motifs, multiple inequivalent sites, both roles, or catalog failures. Not proof of no reaction.',
    }
    dump(output / 'dimension-definitions.json', definitions)
    dump(output / 'figure-specification.json', {'layout': '2 x 6; ene top row, diene bottom row; one chemical dimension per column',
         'figure_inches': [30, 15], 'width_height_ratio': 2.0,
         'baseline': prep['baseline'], 'colors': COLORS, 'groups': list(GROUPS),
         'denominator': 'All unique role-specific isomeric molecules, including unassigned history',
         'bar_scale': '0-100% in every composition panel; signed percentage-point differences in companion figure',
         'uncertainty': 'Exact descriptive census counts under frozen definitions; no inferential error bars',
         'normalization': 'Independent dimension marginals; functional categories overlap'})
    caption = ('Grouped bars compare screened-pool, final-sample and historical unique isomeric substrates separately by ene/diene role. '
               'Each panel contains one chemical dimension; no compound class identifiers are used. '
               'The complete P95-screened pool supplies the reference, with no random subsampling. '
               'Every role-specific historical substrate remains in the denominator; those not assignable by the frozen '
               'role-exclusive unique-site classifier are shown as hatched Unassigned bars. Functional tags overlap. '
               'The companion figure shows differences from the screened pool in percentage points. '
               'Bars describe exact inventories under these annotation rules, not reactivity or statistical significance.')
    dump(output / 'captions-and-alt-text.json', {'caption': caption,
         'alt_text': 'Twelve grouped bar panels compare six independent chemical dimensions for ene and diene substrates. '
                     'Green denotes the full screened pool, orange final selected molecules and purple historical molecules. '
                     'Hatched final categories show unresolved historical site assignments.'})
    dump(output / 'visual-claim-ledger.json', [
        {'claim': 'The screened reference is a complete inventory', 'evidence': 'preparation.json and validation.json'},
        {'claim': 'Chemical dimensions are marginalized independently', 'evidence': 'dimension-comparison.csv and dimension-definitions.json'},
        {'claim': 'Unassignable history remains visible', 'evidence': 'historical-features.json; all-group denominators in dimension-comparison.csv'},
    ])
    dump(output / 'figure-quality.json', {'DATA_STATUS': 'PROVIDED', 'STYLE_STATUS': 'UNVERIFIED',
         'REPRODUCIBILITY_STATUS': 'CODED', 'EXPORT_STATUS': 'READY', 'INTEGRITY_STATUS': 'PASS_WITH_WARNINGS',
         'visual_review_complete': False, 'warnings': ['Approximately half the historical molecules do not have a unique role-exclusive supported site.',
         'Classified historical percentages use the entire historical denominator; they are not the distribution conditional on successful classification.',
         'Site annotation is not assignment of the historical reaction center.'], 'renderer_sha256': digest(Path(__file__))})
    lines = ['# Substrate chemical dimensions versus the screened pool', '',
             '![Composition](figures/chemical-dimensions-comparison.png)', '',
             '![Differences](figures/chemical-dimensions-vs-pool.png)', '', caption, '',
             '## Denominators and pairing', '', prep['weighting'] + '. ' + prep['cartesian_equivalence'] + '.', '',
             'Historical substrates are deduplicated by role, not weighted by how many historical pairs contain them. '
             'Unrestricted ZINC is omitted because it is not a screened role-specific substrate inventory.', '',
             '## Annotation coverage', '', '| Role | Pool | Final | History | History classified |', '|---|---:|---:|---:|---:|']
    for role in ('ene', 'diene'):
        t = prep['totals'][role]
        lines.append(f'| {role} | {t["screened"]:,} | {t["selected"]:,} | {t["history"]:,} | '
                     f'{prep["historical_classification_status"][role]["classified"]:,} |')
    lines += ['', '## Dimension definitions', ''] + [f'- **{k}**: {v}' for k, v in definitions.items()]
    lines += ['', '## Reproduction', '', '```bash',
              'PYTHONPATH=packages/tricycle-core/src:packages/tricycle-rits/src:packages/tricycle-reactionopt/src uv run --project analysis --locked python -m analysis.literature.substrate_marginals prepare configs/da-substrate-marginals.toml',
              f'uv run --project analysis --group chemical-space --locked python -m analysis.literature.substrate_marginals render {output}',
              '```', '', 'Preparation requires a fresh output directory. Source bindings and the frozen classifier/RDKit version are validated.', '']
    (output / 'substrate-dimensions-report.md').write_text('\n'.join(lines))
    package(output)


def package(output: Path) -> None:
    dump(output / 'manifest.json', {'files': [{'path': str(p.relative_to(output)), 'sha256': digest(p)}
         for p in sorted(output.rglob('*')) if p.is_file() and p.name not in ('manifest.json', 'chemical-dimensions.zip')]})
    with zipfile.ZipFile(output / 'chemical-dimensions.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(output.rglob('*')):
            if p.is_file() and p.suffix in ('.png', '.pdf', '.svg', '.csv', '.md', '.json'):
                archive.write(p, p.relative_to(output))
