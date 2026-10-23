"""Publish the catalyst-eligible DA inventory and its retained projection subset."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .paper_report import identifiers, parent_identifier, table
from .projections import dump, load, render, sha256, source_type, write_csv


def build(source_review: Path, bibliography: Path, projections: Path,
          output: Path, exclusions: Path) -> None:
    for directory in [output, exclusions]:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f'Output must be empty: {directory}')
        directory.mkdir(parents=True, exist_ok=True)
    with source_review.open(newline='') as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames)
        original = list(reader)
    if len({row['record_id'] for row in original}) != len(original):
        raise ValueError('Input record IDs are not unique')
    allowed = {'include_data', 'candidate_input_only', 'catalyst_confirmation_pending', 'exclude_catalytic'}
    if any(row['catalyst_only_eligibility'] not in allowed for row in original):
        raise ValueError('Unrecognized catalyst eligibility decision')
    kept = [dict(row, source_category=source_type(row)) for row in original
            if row['catalyst_only_eligibility'] == 'include_data']
    if any(row['source_category'] not in {'Experimental', 'Computed'} for row in kept):
        raise ValueError('Input-only candidates cannot enter the reaction release')
    write_csv(output / 'reactions.csv', kept, columns + ['source_category'])
    for decision in sorted(allowed - {'include_data'}):
        write_csv(exclusions / f'{decision}.csv',
                  [row for row in original if row['catalyst_only_eligibility'] == decision], columns)
    dump(exclusions / 'manifest.json', {
        'purpose': 'Excluded historical observations and input candidates; not part of the current release',
        'source': str(source_review.resolve()), 'source_sha256': sha256(source_review),
        'counts': dict(Counter(row['catalyst_only_eligibility'] for row in original)),
        'files': [{'path': path.name, 'sha256': sha256(path)} for path in sorted(exclusions.glob('*.csv'))],
    })
    figures = output / 'figures'
    render(projections, figure_dir=figures, retained_records=output / 'reactions.csv')
    (figures / 'embedding-metadata.json').write_bytes((projections / 'embedding-metadata.json').read_bytes())
    pairs = load(figures / 'retained-pairs.json')
    stats = load(figures / 'preparation.json')
    by_source = defaultdict(Counter)
    for row in original:
        for key in {parent_identifier(key) for key in identifiers(row['sources'])}:
            decision = row['catalyst_only_eligibility']
            by_source[key][decision] += 1
            if decision == 'include_data':
                by_source[key][source_type(row)] += 1
    source_pairs = defaultdict(set)
    for pair in pairs:
        for key in {parent_identifier(key) for key in identifiers('\n'.join(pair['sources']))}:
            source_pairs[key].add(pair['pair_id'])
    contributions = []
    for entry in load(bibliography):
        key = entry['identifier']
        counts = by_source[key]
        contributions.append({
            'identifier': key, 'kind': entry['kind'], 'title': entry['title'], 'year': entry['year'],
            'retained_observations': counts['include_data'],
            'experimental_observations': counts['Experimental'], 'computed_observations': counts['Computed'],
            'projected_pairs': len(source_pairs[key]),
            'removed_catalyst_unconfirmed': counts['catalyst_confirmation_pending'],
            'excluded_input_candidates': counts['candidate_input_only'],
            'excluded_catalytic': counts['exclude_catalytic'],
            'reported_scope': entry['reported_scope'],
        })
    unknown = set(by_source) - {entry['identifier'] for entry in contributions}
    if unknown:
        raise ValueError(f'Bibliography does not account for source identifiers: {sorted(unknown)}')
    dump(output / 'paper-contributions.json', contributions)
    write_csv(output / 'paper-contributions.csv', contributions, list(contributions[0]))
    papers = [entry for entry in contributions if entry['kind'] == 'publication']
    repositories = [entry for entry in contributions if entry['kind'] == 'repository']
    unresolved = [entry for entry in contributions if entry['kind'] == 'unresolved_source_identifier']
    counts = Counter(row['catalyst_only_eligibility'] for row in original)
    source_counts = Counter(row['source_category'] for row in kept)
    audit = {
        'reaction_observation_rows': len(kept), 'source_categories': dict(source_counts),
        'selection_counts': dict(counts), 'excluded_rows_present_in_release': 0,
        'publication_records': len(papers),
        'publications_with_retained_observations': sum(entry['retained_observations'] > 0 for entry in papers),
        'projection': stats, 'embedding_refitted': False,
        'paper_counts_are_not_additive': True,
        'source_bindings': [{'path': str(path.resolve()), 'sha256': sha256(path)} for path in
                            [source_review, bibliography, projections / 'pairs.json',
                             projections / 'pca-scores.npy', projections / 'tsne.npy', projections / 'umap.npy']],
        'generator_sha256': sha256(Path(__file__)),
    }
    dump(output / 'report-audit.json', audit)
    lines = [
        '# Diels–Alder literature reaction data and substrate space', '', 'Date: 21 October 2026', '',
        f'The current table contains **{len(kept):,} reaction or condition observations** from the existing '
        'literature inventory. Catalyst-unconfirmed records have been removed. This is a curated inventory, '
        'not an exhaustive census of DA literature.', '',
        '[Current reaction table](reactions.csv) | [Per-source contribution table](paper-contributions.csv)', '',
        '## Inclusion and counting rules', '',
        f'- Removed **{counts["catalyst_confirmation_pending"]:,} catalyst-unconfirmed observations** from the release.',
        f'- Excluded **{counts["candidate_input_only"]:,} reconstructed input-only candidates** from reaction counts and plots.',
        '- Only `catalyst_only_eligibility = include_data` records remain. Missing product identity, '
        'mechanism details or independent IRC verification do not independently exclude a record under '
        'the requested catalyst-only rule. Historical evidence flags remain unchanged.',
        '- Previous noncatalytic screening is retained; this update is not a fresh protocol audit of every older row.',
        '- Rows can represent different conditions, computational methods, product stages or negative tests. '
        'They are not counts of independent unique chemical reactions.',
        '- Each record contributes once to each cited publication. Papers and repositories can share data; '
        'their counts are not additive. A zero indicates no retained extracted rows, not zero reactions in a paper.',
        '- Original evidence, removed rows and input candidates are preserved in a separate audit archive. '
        'They are absent from the current reaction CSV and projection provenance.', '',
    ]
    lines += table(['Current release quantity', 'Count'], [
        ['Reaction or condition observations', f'{len(kept):,}'],
        ['Experimental source observations', f'{source_counts["Experimental"]:,}'],
        ['Computed source observations', f'{source_counts["Computed"]:,}'],
        ['Publications with retained observations', audit['publications_with_retained_observations']],
        ['All identified screened publication records', len(papers)],
        ['Projected ordered ene/diene pairs', f'{len(pairs):,}'],
        ['Projected retained observation rows', f'{stats["eligible_observation_rows"]:,}'],
        ['Retained rows without independent recoverable roles', f'{stats["omitted_rows"]:,}'],
        ['Distinct projected ene molecules', f'{stats["unique_ene"]:,}'],
        ['Distinct projected diene molecules', f'{stats["unique_diene"]:,}'],
    ])
    lines += ['## Projection distributions', '',
              '![Retained DA substrate pairs: ECFP6 PCA, t-SNE and UMAP](figures/ecfp6-projections.png)', '',
              '**These are retained subsets of the original full-inventory embeddings.** The fits and '
              'coordinates have not been recomputed. Excluded points and their provenance are removed; '
              'pairs with at least one retained observation remain. Source membership is recalculated '
              'from retained observations only. PCA variance labels refer to the original full-space fit.', '',
              (figures / 'figure-caption.txt').read_text().strip(), '',
              '[PCA](figures/pca.png) | [t-SNE](figures/tsne.png) | [UMAP](figures/umap.png) | '
              '[Point coordinates and retained provenance](figures/projection-coordinates.csv) | '
              '[Retained rows omitted from projections](figures/omitted-records.csv)', '',
              '## Contribution of every identified publication', '',
              'All screened publication records are listed for completeness, including zero-contribution '
              'papers. The removed column counts catalyst-unconfirmed rows; input candidates are separate. '
              'Reported scope describes the source, not an assertion that its entire scope was extracted.', '']
    headers = ['Paper', 'Year', 'Retained rows', 'Experimental', 'Computed', 'Projected pairs',
               'Removed uncertain', 'Input candidates excluded', 'Reported scope']
    lines += table(headers, [
        [f'[{entry["title"]}](https://doi.org/{entry["identifier"]})', entry['year'],
         entry['retained_observations'], entry['experimental_observations'], entry['computed_observations'],
         entry['projected_pairs'], entry['removed_catalyst_unconfirmed'], entry['excluded_input_candidates'],
         entry['reported_scope']]
        for entry in sorted(papers, key=lambda entry: (entry['year'] or 0, entry['identifier']))
    ])
    lines += ['## Repository contributions', '', 'Repository counts overlap publication counts.', '']
    lines += table(['Repository', 'Retained rows', 'Projected pairs', 'Removed uncertain', 'Inputs excluded'], [
        [f'[{entry["identifier"]}](https://doi.org/{entry["identifier"]})', entry['retained_observations'],
         entry['projected_pairs'], entry['removed_catalyst_unconfirmed'], entry['excluded_input_candidates']]
        for entry in repositories
    ])
    lines += ['## Historical unresolved citations', '',
              f'The historical inventory contains {len(unresolved)} unresolved literal source identifiers, '
              'which are not counted as confirmed publications. Their current contribution and exclusion '
              'counts remain in the per-source CSV. No missing DOI suffix or molecular structure was inferred.', '',
              '## Data fields and limitations', '',
              '`ene`, `diene`, `product` and `sources` retain the original source values. Some entries are '
              'source compound labels rather than SMILES; intramolecular entries retain `whole_reactant`. '
              'Missing products and later ligation/cascade endpoints remain explicitly flagged. Do not treat '
              'every endpoint as an elementary DA adduct. Projections use only separately typed, source-bound '
              'molecular graphs, never compound-label guesses.', '',
              '`source_category` is the experimental/computational classification used for this release; '
              '`data_type` preserves the original export classification. Optional yield, rate, activation '
              'energy, reaction energy, selectivity, temperature, solvent, time, additives and source locators '
              'remain available when reported. Units, qualifiers, methods, reference conventions and original '
              'evidence flags must be consulted before comparing performance.', '',
              'All outputs are in English. No new literature acquisition, reaction enumeration or quantum '
              'calculation was performed for this filtering update.', '']
    (output / 'da-literature-report.md').write_text('\n'.join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-review', type=Path, required=True)
    parser.add_argument('--bibliography', type=Path, required=True)
    parser.add_argument('--projections', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--exclusions', type=Path, required=True)
    args = parser.parse_args()
    build(args.source_review, args.bibliography, args.projections, args.out, args.exclusions)


if __name__ == '__main__':
    main()
