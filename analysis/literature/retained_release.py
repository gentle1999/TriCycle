"""Publish the computational DA inventory and its retained projection subset."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

from .paper_report import identifiers, parent_identifier, table
from .projections import dump, load, render, retained_pair_subset, sha256, source_type, write_csv


def computational_records(records: list[dict]) -> list[dict]:
    """Require both existing catalyst eligibility and computational evidence."""
    return [dict(row, source_category='Computed') for row in records
            if row['catalyst_only_eligibility'] == 'include_data'
            and source_type(row) == 'Computed']


def publication_scope(records: list[dict], pairs: list[dict], bibliography: list[dict],
                      policy: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Assign each observation to its earliest paper before counting pair support."""
    minimum = policy['minimum_pairs']
    if type(minimum) is not int or minimum < 1:
        raise ValueError('minimum_pairs must be a positive integer')
    publications = {entry['identifier']: entry for entry in bibliography if entry['kind'] == 'publication'}
    dates = {key: date.fromisoformat(value['date']) for key, value in policy['publication_dates'].items()}
    owners, citations = {}, {}
    for row in records:
        keys = {parent_identifier(key) for key in identifiers(row['sources'])} & publications.keys()
        citations[row['record_id']] = keys
        if not keys:
            raise ValueError(f'No publication identified for {row["record_id"]}')
        years = {key: int(publications[key]['year']) for key in keys}
        earliest = [key for key in keys if years[key] == min(years.values())]
        if len(earliest) > 1:
            if any(key not in dates for key in earliest):
                raise ValueError('Shared same-year sources require verified publication dates')
            if any(dates[key].year != years[key] for key in earliest):
                raise ValueError('Publication date disagrees with bibliography year')
            first_date = min(dates[key] for key in earliest)
            earliest = [key for key in earliest if dates[key] == first_date]
            if len(earliest) > 1:
                raise ValueError('Earliest source is tied; explicit source review is required')
        owners[row['record_id']] = earliest[0]
    original_pairs, _ = retained_pair_subset(pairs, records)
    pair_ids = defaultdict(set)
    for pair in original_pairs:
        for record_id in pair['record_ids']:
            pair_ids[owners[record_id]].add(pair['pair_id'])
    cited = set().union(*citations.values()) if citations else set()
    decisions = [{
        'identifier': key, 'title': publications[key]['title'], 'year': publications[key]['year'],
        'attributed_pairs': len(pair_ids[key]), 'minimum_pairs': minimum,
        'decision': 'retain' if len(pair_ids[key]) >= minimum else 'exclude',
    } for key in sorted(cited)]
    admitted = {row['identifier'] for row in decisions if row['decision'] == 'retain'}
    kept, assignments = [], []
    for row in records:
        owner = owners[row['record_id']]
        keep = owner in admitted
        assignments.append({'record_id': row['record_id'], 'primary_publication': owner,
                            'original_sources': row['sources'],
                            'removed_publications': sorted(citations[row['record_id']] - {owner}),
                            'decision': 'retain' if keep else 'exclude_publication_scope'})
        if keep:
            # Repository locators remain evidence; later papers no longer receive attribution.
            sources = [line for line in row['sources'].splitlines()
                       if not ({parent_identifier(key) for key in identifiers(line)} & (publications.keys() - {owner}))]
            kept.append({**row, 'sources': '\n'.join(sources)})
    return kept, decisions, assignments


def build(source_review: Path, bibliography: Path, projections: Path,
          output: Path, exclusions: Path, *, publication_policy: Path | None = None) -> None:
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
    eligible = [row for row in original if row['catalyst_only_eligibility'] == 'include_data']
    if any(source_type(row) not in {'Experimental', 'Computed'} for row in eligible):
        raise ValueError('Input-only candidates cannot enter the reaction release')
    kept = computational_records(original)
    publication_decisions: list[dict] = []
    assignments: list[dict] = []
    if publication_policy is not None:
        kept, publication_decisions, assignments = publication_scope(
            kept, load(projections / 'pairs.json'), load(bibliography), load(publication_policy))
        write_csv(exclusions / 'publication-decisions.csv', publication_decisions, list(publication_decisions[0]))
        write_csv(exclusions / 'record-attribution.csv', assignments, list(assignments[0]))
        excluded_ids = {row['record_id'] for row in assignments if row['decision'] != 'retain'}
        write_csv(exclusions / 'excluded_publication_scope.csv',
                  [row for row in original if row['record_id'] in excluded_ids], columns)
    if not kept:
        raise ValueError('No eligible computational observations')
    excluded_experimental = [row for row in eligible if source_type(row) == 'Experimental']
    write_csv(exclusions / 'excluded_experimental.csv', excluded_experimental, columns)
    write_csv(output / 'reactions.csv', kept, columns + ['source_category'])
    for decision in sorted(allowed - {'include_data'}):
        write_csv(exclusions / f'{decision}.csv',
                  [row for row in original if row['catalyst_only_eligibility'] == decision], columns)
    dump(exclusions / 'manifest.json', {
        'purpose': 'Excluded historical observations and input candidates; not part of the current release',
        'source': str(source_review.resolve()), 'source_sha256': sha256(source_review),
        'counts': dict(Counter(row['catalyst_only_eligibility'] for row in original)),
        'excluded_experimental_observations': len(excluded_experimental),
        'files': [{'path': path.name, 'sha256': sha256(path)} for path in sorted(exclusions.glob('*.csv'))],
    })
    figures = output / 'figures'
    render(projections, figure_dir=figures, retained_records=output / 'reactions.csv')
    (figures / 'embedding-metadata.json').write_bytes((projections / 'embedding-metadata.json').read_bytes())
    pairs = load(figures / 'retained-pairs.json')
    stats = load(figures / 'preparation.json')
    by_source: dict[str, Counter] = defaultdict(Counter)
    kept_sources = {row['record_id']: {parent_identifier(key) for key in identifiers(row['sources'])}
                    for row in kept}
    for row in original:
        for key in {parent_identifier(key) for key in identifiers(row['sources'])}:
            decision = row['catalyst_only_eligibility']
            if decision == 'include_data' and source_type(row) == 'Experimental':
                decision = 'excluded_experimental'
            elif decision == 'include_data' and key not in kept_sources.get(row['record_id'], set()):
                decision = 'excluded_publication_scope'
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
            'excluded_experimental': counts['excluded_experimental'],
            'excluded_publication_scope': counts['excluded_publication_scope'],
            'reported_scope': entry['reported_scope'],
        })
    unknown = set(by_source) - {entry['identifier'] for entry in contributions}
    if unknown:
        raise ValueError(f'Bibliography does not account for source identifiers: {sorted(unknown)}')
    dump(exclusions / 'all-screened-paper-contributions.json', contributions)
    contributions = [entry for entry in contributions if entry['retained_observations'] > 0]
    dump(output / 'paper-contributions.json', contributions)
    write_csv(output / 'paper-contributions.csv', contributions, list(contributions[0]))
    papers = [entry for entry in contributions if entry['kind'] == 'publication']
    repositories = [entry for entry in contributions if entry['kind'] == 'repository']
    unresolved = [entry for entry in contributions if entry['kind'] == 'unresolved_source_identifier']
    counts = Counter(row['catalyst_only_eligibility'] for row in original)
    source_counts = Counter(row['source_category'] for row in kept)
    audit = {
        'reaction_observation_rows': len(kept), 'source_categories': dict(source_counts),
        'historical_source_scope': 'Computed observations only',
        'excluded_experimental_observations': len(excluded_experimental),
        'selection_counts': dict(counts), 'excluded_rows_present_in_release': 0,
        'publication_records': len(papers),
        'publications_with_retained_observations': sum(entry['retained_observations'] > 0 for entry in papers),
        'projection': stats, 'embedding_refitted': False,
        'paper_counts_are_not_additive': True,
        'publication_policy': load(publication_policy) if publication_policy is not None else None,
        'publication_decisions': publication_decisions,
        'publication_attribution_exclusive': publication_policy is not None,
        'excluded_publication_scope_observations': sum(row['decision'] != 'retain' for row in assignments),
        'source_bindings': [{'path': str(path.resolve()), 'sha256': sha256(path)} for path in
                            [source_review, bibliography, projections / 'pairs.json',
                             projections / 'pca-scores.npy', projections / 'tsne.npy', projections / 'umap.npy',
                             *([publication_policy] if publication_policy is not None else [])]],
        'generator_sha256': sha256(Path(__file__)),
    }
    dump(output / 'report-audit.json', audit)
    lines = [
        '# Computational Diels–Alder literature reaction data and substrate space', '',
        f'Date: {datetime.now().astimezone().date().isoformat()}', '',
        f'The current table contains **{len(kept):,} reaction or condition observations** from the existing '
        'computational literature inventory. Experimental and catalyst-unconfirmed records have been removed. This is a curated inventory, '
        'not an exhaustive census of DA literature.', '',
        '[Current reaction table](reactions.csv) | [Per-source contribution table](paper-contributions.csv)', '',
        '## Inclusion and counting rules', '',
        f'- Excluded **{len(excluded_experimental):,} experimental observations** because experimental '
        'literature coverage is incomplete and outside the selected historical reference scope.',
        '- Only computational observations contribute to the historical space. Experimental kinetics '
        'compilations remain excluded even when their original export label says `Computed`. Mixed-source '
        'papers and molecular pairs retain only their computational observations and provenance.',
        f'- Removed **{counts["catalyst_confirmation_pending"]:,} catalyst-unconfirmed observations** from the release.',
        f'- Excluded **{counts["candidate_input_only"]:,} reconstructed input-only candidates** from reaction counts and plots.',
        '- Only computational `catalyst_only_eligibility = include_data` records remain. Missing product identity, '
        'mechanism details or independent IRC verification do not independently exclude a record under '
        'the requested catalyst-only rule. Historical evidence flags remain unchanged.',
        '- Previous noncatalytic screening is retained; this update is not a fresh protocol audit of every older row.',
        '- Rows can represent different conditions, computational methods, product stages or negative tests. '
        'They are not counts of independent unique chemical reactions.',
        ('- Shared observation records are attributed exclusively to the earliest publication. '
         'The minimum per-publication ordered-pair count is applied after attribution. Identical substrate '
         'pairs in independent calculations are not treated as shared observation records. Repository '
         'counts overlap publication counts.' if publication_policy is not None else
         '- Each record contributes once to each cited publication. Papers and repositories can share data; '
         'their counts are not additive. A zero indicates no retained extracted rows, not zero reactions in a paper.'),
        '- Original evidence, removed rows and input candidates are preserved in a separate audit archive. '
        'They are absent from the current reaction CSV and projection provenance.', '',
    ]
    lines += table(['Current release quantity', 'Count'], [
        ['Reaction or condition observations', f'{len(kept):,}'],
        ['Experimental source observations', f'{source_counts["Experimental"]:,}'],
        ['Computed source observations', f'{source_counts["Computed"]:,}'],
        ['Publications with retained observations', audit['publications_with_retained_observations']],
        ['Contributing publication records', len(papers)],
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
              'Only publications with retained computational observations are listed. The full screened '
              'bibliography remains in the exclusion audit. The removed column counts catalyst-unconfirmed rows; input candidates are separate. '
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
              '`ene`, `diene` and `product` retain the original source values. When publication attribution '
              'is enabled, `sources` retains the earliest paper and original nonpublication locators; the '
              'attribution audit preserves all original citations. Some entries are '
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
    if publication_policy is not None:
        dump(output / 'publication-policy.json', load(publication_policy))
        write_csv(output / 'publication-decisions.csv', publication_decisions, list(publication_decisions[0]))
        with (output / 'da-literature-report.md').open('a') as stream:
            stream.write('\n## Publication scope decisions\n\n'
                         f'Minimum attributed ordered substrate pairs per publication: '
                         f'**{load(publication_policy)["minimum_pairs"]}**. '
                         'Attribution precedes filtering; excluded early records are not reassigned to later papers.\n\n'
                         '[All publication decisions](publication-decisions.csv) | '
                         '[Publication-date evidence](publication-policy.json)\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-review', type=Path, required=True)
    parser.add_argument('--bibliography', type=Path, required=True)
    parser.add_argument('--projections', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--exclusions', type=Path, required=True)
    parser.add_argument('--publication-policy', type=Path)
    args = parser.parse_args()
    build(args.source_review, args.bibliography, args.projections, args.out, args.exclusions,
          publication_policy=args.publication_policy)


if __name__ == '__main__':
    main()
