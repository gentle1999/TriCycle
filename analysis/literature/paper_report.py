"""Audit per-publication contributions and author a Markdown DA inventory report."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from .projections import (
    TYPE_ORDER,
    canonical_smiles,
    dump,
    load,
    sha256,
    source_categories,
    source_type,
)


def clean(value: str) -> str:
    return re.sub(r'\s+', ' ', html.unescape(re.sub('<[^>]+>', '', value))).strip()


def identifiers(sources: str) -> set[str]:
    """Preserve source identifiers literally; do not complete truncated DOIs."""
    result = set()
    for line in sources.splitlines():
        line = line.strip()
        match = re.search(r'https?://(?:dx\.)?doi\.org/(.+)$', line, re.I)
        result.add(match.group(1).lower() if match else line)
    return result - {''}


def parent_identifier(identifier: str) -> str:
    """An ACS supplement belongs to its parent publication, not a second paper."""
    return re.sub(r'\.s\d+$', '', identifier, flags=re.I)


def tier(row: dict) -> str:
    if row['evidence_status'] == 'enumerated_input_not_verified_computation':
        return 'reconstructed'
    return 'accepted' if row['verification_status'] == 'Accepted in prior inventory' else 'pending'


def cached_metadata(data: Path, reports: Path) -> dict:
    metadata = {}

    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if value.get('DOI') and value.get('title'):
                doi = value['DOI'].lower()
                date = value.get('published', value.get('issued', {})).get('date-parts', [['']])[0]
                metadata[doi] = {
                    'doi': doi, 'title': clean(value['title'][0]),
                    'authors': [clean(' '.join([a.get('given', ''), a.get('family', '')]))
                                for a in value.get('author', [])],
                    'year': date[0] if date else '',
                    'journal': clean((value.get('container-title') or [''])[0]),
                }
            for key in ['message', 'items']:
                if key in value:
                    visit(value[key])

    for path in sorted((data / 'sources').rglob('*crossref*.json')):
        try:
            visit(load(path))
        except (ValueError, UnicodeDecodeError):
            continue
    visit(load(data / 'sources/title-search.json'))
    for path in sorted(reports.rglob('bibliography.json')):
        for row in load(path):
            if row.get('title') and row.get('doi'):
                metadata[row['doi'].lower()] = {**row, 'title': clean(row['title'])}
    return metadata


def citation(entry: dict, identifier: str) -> str:
    title = entry.get('title', 'Bibliographic title not resolved')
    authors = entry.get('authors') or []
    lead = (authors[0] + (' et al.' if len(authors) > 1 else '.') + ' ') if authors else ''
    year = str(entry.get('year', ''))
    journal = entry.get('journal') or ''
    return f'{lead}{title.rstrip(". ")}. {journal} ({year}). [DOI {identifier}](https://doi.org/{quote(identifier, safe="/()")})'


def mdcell(value) -> str:
    return str(value).replace('|', '\\|').replace('\n', ' ')


def table(headers: list[str], rows: list[list]) -> list[str]:
    return ['| ' + ' | '.join(headers) + ' |',
            '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(mdcell(v) for v in row) + ' |' for row in rows], '']


def build(root: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Report output must be empty: {output}')
    data = root / 'artifacts/datasets/da-literature/2026-10-20'
    reports = root / 'reports/da-literature'
    latest = reports / '2026-10-21'
    summary_path = latest / 'da-reaction-summary/workbook-data.json'
    provenance_path = latest / 'da-reaction-summary/summary-provenance.json'
    provenance = load(provenance_path)
    rows = load(summary_path)['sheets'][0]['rows']
    for binding in provenance['source_files']:
        if sha256(root / binding['path']) != binding['sha256']:
            raise ValueError(f'Source hash changed: {binding["path"]}')
    observations = {x['observation_id']: x for x in [json.loads(v) for v in
                    (latest / 'reaction-table-pyrazole-extensions/observations.jsonl').read_text().splitlines()]}
    exp = {x['record_id']: x for sheet in load(latest / 'experimental-scope-pyrazole-extensions/workbook-data.json')['sheets']
           if sheet['name'] in ['Experimental', 'KineticsPending', 'MechanismPending', 'DielectricPending']
           for x in sheet['rows']}
    annotations = {x['doi'].lower(): x for x in load(data / 'study-annotations.json')}
    metadata = cached_metadata(data, reports)
    original_pairs = load(latest / 'ecfp6-projections/pairs.json')
    row_to_pair = {record_id: pair['pair_id'] for pair in original_pairs for record_id in pair['record_ids']}
    stats = defaultdict(lambda: {'accepted': 0, 'pending': 0, 'reconstructed': 0, 'issues': 0,
                                 'observations': 0, 'reactions': set(), 'pairs': set(), 'source_types': set()})
    global_counts = Counter()
    global_types = Counter()
    raw_aliases = defaultdict(set)
    id_types = {}
    linked_ids = set()
    classification_corrections = []
    all_reactions = set()
    for row, origin in zip(rows, provenance['origin_row_ids'], strict=True):
        keys = {parent_identifier(value) for value in identifiers(row['sources'])}
        for raw in identifiers(row['sources']):
            raw_aliases[parent_identifier(raw)].add(raw)
        linked_ids.update(keys)
        if row['data_type'] == 'Source issue':
            for key in keys:
                stats[key]['issues'] += 1
            continue
        evidence_tier = tier(row)
        kind = source_type(row)
        id_types[row['record_id']] = kind
        global_counts[evidence_tier] += 1
        global_types[kind] += 1
        if kind == 'Experimental' and row['data_type'] == 'Computed':
            classification_corrections.append({'record_id': row['record_id'],
                                               'method': row['method_and_reference'],
                                               'sources': row['sources']})
        native = (observations[origin['source_id']] if origin['kind'].startswith('computed')
                  else exp[origin['source_id']])
        product = canonical_smiles(native.get('product_smiles') or '')
        whole = canonical_smiles(row.get('whole_reactant') or '')
        ene = canonical_smiles(native.get('ene_smiles') or '')
        diene = canonical_smiles(native.get('diene_smiles') or '')
        reaction = (('intramolecular', whole, product) if whole and product else
                    ('intermolecular', ene, diene, product) if ene and diene and product else None)
        if reaction:
            all_reactions.add(reaction)
        for key in keys:
            item = stats[key]
            item[evidence_tier] += 1
            item['observations'] += 1
            item['source_types'].add(kind)
            if reaction:
                item['reactions'].add(reaction)
            if row['record_id'] in row_to_pair:
                item['pairs'].add(row_to_pair[row['record_id']])
    corrected_pairs = []
    for pair in original_pairs:
        types = sorted({id_types[r] for r in pair['record_ids']})
        corrected_pairs.append({**pair, 'inventory_source_types': pair['source_types'],
                                'source_types': types,
                                'source_type': ' + '.join(v for v in TYPE_ORDER if v in types)})
    memberships = Counter(category for pair in corrected_pairs for category in source_categories(pair))
    both = sum(len(source_categories(pair)) == 2 for pair in corrected_pairs)
    # Paused acquisitions remain in the bibliography with no imported observations.
    paused = {'10.1021/acs.joc.7b01673', '10.1021/acs.joc.8b02537', '10.1021/ja4064958'}
    papers = set(annotations) | paused
    papers.update(key for key in linked_ids if key in metadata
                  and not key.startswith(('10.5281/', '10.6084/')))
    repositories = {key for key in linked_ids if key.startswith(('10.5281/', '10.6084/'))}
    unresolved = linked_ids - papers - repositories
    extracted = sorted([doi for doi in papers if stats[doi]['observations']],
                       key=lambda doi: (-stats[doi]['observations'], doi))
    no_rows = sorted(papers - set(extracted), key=lambda doi: (str(metadata.get(doi, {}).get('year', '')), doi))
    output.mkdir(parents=True, exist_ok=True)
    dump(output / 'projection-source-categories.json', corrected_pairs)
    dump(output / 'source-classification-corrections.json', classification_corrections)
    records = []
    for key in sorted(papers | repositories | unresolved):
        count = stats[key]
        records.append({
            'identifier': key, 'kind': 'publication' if key in papers else 'repository' if key in repositories else 'unresolved_source_identifier',
            'title': metadata.get(key, {}).get('title'), 'year': metadata.get(key, {}).get('year'),
            **{field: count[field] for field in ['observations', 'accepted', 'pending', 'reconstructed', 'issues']},
            'resolved_reactions': len(count['reactions']), 'projected_pairs': len(count['pairs']),
            'source_types': sorted(count['source_types']), 'raw_identifiers': sorted(raw_aliases[key]),
            'reported_scope': annotations.get(key, {}).get('reported_space', ''),
            'review_status': annotations.get(key, {}).get('screening_status', ''),
        })
    dump(output / 'paper-contributions.json', records)
    lines = [
        '# Diels Alder literature data and substrate space', '',
        'Date: 21 October 2026', '',
        f'This report lists {len(papers)} publication records involved in the current DA literature inventory, '
        f'including {len(extracted)} with linked reaction observations and {len(no_rows)} without extracted reaction rows. '
        'The scope excludes established catalytic and explicitly nonconcerted DA records from accepted data; '
        'unresolved mechanism or catalyst assignments remain pending. The inventory is not an exhaustive census of DA literature.', '',
        f'The consolidated table contains {sum(global_counts.values()):,} reaction or condition observations and 283 source issue records. '
        f'The projection represents {len(original_pairs):,} distinct, structurally recoverable intermolecular ene/diene pairs. '
        'Observation counts are not counts of independent molecular reactions.', '',
        '## Counting rules', '',
        '- **Accepted observations** retain the previous inventory acceptance status. This does not mean every trajectory or IRC was independently reaudited.',
        '- **Pending observations** have unresolved structure, mechanism, catalyst eligibility or pathway evidence. Reconstructed inputs are separated from this column.',
        '- **Reconstructed inputs** are reverse DA cuts of source product structures without a confirmed successful computed pathway. They are not new QM results.',
        '- **Resolved endpoint sets** count distinct source-bound molecular endpoints, including product identity. Intermolecular roles are ordered; intramolecular reactants remain whole. Missing structures are not inferred. A product can be an initial adduct or a later ligation or cascade endpoint; this count does not establish a unique elementary DA step.',
        '- **Projected pairs** count distinct ordered ene/diene pairs in the attached figures. Products, methods and conditions do not create extra pair points. Missing product identity does not prevent a reactant-pair projection.',
        '- A record is linked once to each cited publication. Papers can reuse or share records; per-paper counts must not be summed as independent new data. Repository copies and supplementary DOIs do not create additional papers.',
        '- Zero means no reaction rows extracted into this snapshot. It does not mean the publication contains no DA reactions.', '',
        'Repeated rows from the same source can also represent different product stages or parallel exports. '
        'In particular, the TCO/tetrazine repository is linked to 610 inventory rows: 305 early initial-adduct '
        'representations plus 305 subsequently curated kinetic conditions and final ligation endpoints. '
        'They are not 610 independent kinetic measurements. Product stages and source reuse are retained '
        'rather than silently merged.', '',
    ]
    lines += table(['Inventory quantity', 'Count'], [
        ['Reaction or condition observations', f'{sum(global_counts.values()):,}'],
        ['Accepted observations', f'{global_counts["accepted"]:,}'],
        ['Pending observations excluding reconstructed inputs', f'{global_counts["pending"]:,}'],
        ['Reconstructed inputs', f'{global_counts["reconstructed"]:,}'],
        ['Distinct resolved endpoint sets across all evidence tiers', f'{len(all_reactions):,}'],
        ['Distinct projected ene/diene pairs', f'{len(original_pairs):,}'],
        ['Publications with linked observations', len(extracted)],
        ['Other screened cited or paused acquisition publications', len(no_rows)],
        ['Repository identifiers', len(repositories)], ['Unresolved source identifiers', len(unresolved)],
    ])
    lines += ['## Projection distributions', '',
              '![ECFP6 projections colored by experimental and computational source](figures/ecfp6-projections.png)', '',
              f'Orange marks experimental sources ({memberships["Experimental"]:,} pair memberships); '
              f'blue marks computational sources ({memberships["Computed"]:,}, including reconstructed inputs). '
              f'{both:,} pairs have both sources and use two-color markers, so source counts overlap. '
              'Colors indicate source type, not mechanism acceptance.', '',
              'ECFP6 uses radius three, 2048 bits per molecule, with chirality enabled. Ene and diene vectors are concatenated to 4096 bits. '
              'PCA is centered and unwhitened. t-SNE and UMAP use the same first 50 PCA scores with Euclidean distance, '
              'retaining 43.1% of fingerprint variance; they do not use Tanimoto distance. Seed 42. '
              'Two-dimensional distances and cluster gaps do not establish reaction performance or exhaustive chemical coverage.', '',
              '[PCA figure](figures/pca.png) | [t-SNE figure](figures/tsne.png) | [UMAP figure](figures/umap.png)', '',
              '**Source classification correction.** The old computational export container included 1,526 CIMtools experimental kinetics observations, '
              '490 Ravasco literature kinetics observations and 305 TCO/tetrazine source kinetics observations. '
              f'The {len(classification_corrections):,} observations are treated as experimental sources in this report and its figures, '
              'based on their explicit method descriptions. Molecular identities and PCA, t-SNE and UMAP coordinates are unchanged. '
              'The original workbook and frozen embedding inputs are preserved. Detailed record IDs and evidence are in '
              '[source classification corrections](source-classification-corrections.json).', '',
              '## Publications with linked DA observations', '',
              'Rows are sorted by linked observation count. Upstream references carried by compilations retain their citation links; '
              'a bibliographic metadata match does not independently validate each source-to-row attribution.', '']
    paper_rows = []
    for index, doi in enumerate(extracted, 1):
        s = stats[doi]
        paper_rows.append([index, citation(metadata.get(doi, {}), doi), s['observations'], s['accepted'],
                           s['pending'], s['reconstructed'], len(s['reactions']), len(s['pairs'])])
    lines += table(['No', 'Publication', 'Linked observations', 'Accepted', 'Pending', 'Reconstructed inputs',
                    'Resolved endpoint sets', 'Projected pairs'], paper_rows)
    lines += ['## Other publications in the literature register', '',
              'All entries below have **0 extracted reaction observations** in the current consolidated table. '
              'Reported paper or archive sizes are retained as descriptions and are not silently added to the extracted counts. '
              'Molecular property rows, ML predictions, reviews, corrections and unextracted studies are not completed DA reaction pathways.', '']
    lines += table(['Publication', 'Source reported scope', 'Review status'], [
        [citation(metadata.get(doi, {}), doi), annotations.get(doi, {}).get('reported_space') or
         ('Acquisition paused before structured reaction extraction.' if doi in paused else 'No structured reaction rows imported.'),
         annotations.get(doi, {}).get('screening_status') or 'Paused acquisition'] for doi in no_rows])
    lines += ['## Reported sizes and reuse notes for contributing publications', '',
              'These are source-bound inventory notes, separate from the extracted observation counts above. '
              'Published sizes can refer to pathways, methods, condition series or reused corpora rather than unique reactions.', '']
    lines += table(['Publication DOI', 'Reported scope', 'Qualification and reuse notes'], [
        [f'[{doi}](https://doi.org/{doi})', annotations[doi].get('reported_space', ''),
         annotations[doi].get('curator_notes', '')] for doi in extracted if doi in annotations])
    lines += ['## Repository and supplementary source records', '',
              'These identifiers provide access to data and are not additional independent publications or reactions.', '']
    lines += table(['Identifier', 'Linked observations', 'Accepted', 'Pending', 'Reconstructed inputs'], [
        [f'[{key}](https://doi.org/{key})', stats[key]['observations'], stats[key]['accepted'],
         stats[key]['pending'], stats[key]['reconstructed']] for key in sorted(repositories)])
    lines += ['## Source identifiers requiring bibliographic verification', '',
              'The following literal identifiers occur in the consolidated source ledger but are not verified publication entries in the cached bibliography. '
              'Several are truncated or suspiciously sequential DOI strings from kinetic compilation extraction. '
              'They are retained for auditing and are not asserted to identify additional papers. No missing title or DOI suffix has been invented. '
              'Their linked observations remain pending where recorded; upstream compilation counts already include them.', '']
    lines += table(['Literal source identifier', 'Linked observations', 'Accepted', 'Pending', 'Reconstructed inputs'], [
        [f'`{key}`', stats[key]['observations'], stats[key]['accepted'], stats[key]['pending'],
         stats[key]['reconstructed']] for key in sorted(unresolved)])
    lines += ['## Files and provenance', '',
              '- [Machine readable per source counts](paper-contributions.json)',
              '- [Counts as CSV](paper-contributions.csv)',
              '- [Projection coordinates and source links](figures/projection-coordinates.csv)',
              '- [Report source and counting audit](report-audit.json)', '',
              'The numerical source snapshot is the consolidated summary and its checksum-bound source ledger. '
              'Bibliographic titles, authors and years come from cached Crossref metadata and prior bibliography records; '
              'no new reaction literature collection was performed for this report. Three previously interrupted acquisition papers '
              'are included with zero imported observations. Unreviewed search hits outside this register are not treated as included studies.', '']
    (output / 'da-literature-report.md').write_text('\n'.join(lines))
    with (output / 'paper-contributions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in record.items()})
    audit = {
        'publication_records': len(papers), 'publications_with_reaction_observations': len(extracted),
        'publications_without_extracted_rows': len(no_rows), 'repository_identifiers': len(repositories),
        'unresolved_source_identifiers': len(unresolved), 'global_observation_counts': dict(global_counts),
        'global_source_type_counts_after_method_review': dict(global_types),
        'distinct_resolved_reactions': len(all_reactions), 'projected_pairs': len(original_pairs),
        'corrected_projection_memberships': dict(memberships), 'projection_source_overlap': both,
        'method_based_classification_corrections': len(classification_corrections),
        'annotated_citations': len(annotations),
        'all_annotated_citations_included': set(annotations) <= papers,
        'all_literal_source_identifiers_accounted_for': linked_ids <= papers | repositories | unresolved,
        'paper_counts_not_additive': True, 'report_language': 'English',
        'source_bindings': [{'path': str(path.resolve()), 'sha256': sha256(path)} for path in
                            [summary_path, provenance_path, data / 'study-annotations.json',
                             latest / 'ecfp6-projections/pairs.json', latest / 'ecfp6-projections/pca-scores.npy',
                             latest / 'ecfp6-projections/tsne.npy', latest / 'ecfp6-projections/umap.npy']],
    }
    dump(output / 'report-audit.json', audit)
    print(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.root.resolve(), args.out.resolve())


if __name__ == '__main__':
    main()
