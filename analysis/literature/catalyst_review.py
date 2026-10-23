"""Apply explicit source reviews under a catalyst-only literature inclusion rule."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem

from .paper_report import identifiers, parent_identifier, table
from .projections import dump, load, sha256

INCLUDED = {'retained_previous_uncatalyzed', 'no_catalyst_modeled', 'no_added_catalyst_reported'}
VALID = INCLUDED | {'input_only_no_catalyst_modeled', 'catalyst_status_unresolved', 'catalytic'}


def eligibility(status: str) -> str:
    if status not in VALID:
        raise ValueError(f'Unknown catalyst review status: {status}')
    if status in INCLUDED:
        return 'include_data'
    if status == 'input_only_no_catalyst_modeled':
        return 'candidate_input_only'
    return 'exclude_catalytic' if status == 'catalytic' else 'catalyst_confirmation_pending'


def validate_lording_model(observation: dict) -> None:
    """Catalytic comparisons must not be admitted by a paper-wide decision."""
    expected = Counter()
    for role in ['ene_smiles', 'diene_smiles']:
        mol = Chem.MolFromSmiles(observation[role])
        if mol is None:
            raise ValueError('Missing native Lording model substrate')
        expected.update(atom.GetAtomicNum() for atom in Chem.AddHs(mol).GetAtoms())
    actual = Counter(atom[0] for atom in observation['raw_native_TS']['raw_atomic_numbers_and_coordinates'])
    if actual != expected:
        raise ValueError('Native TS includes additional or missing species; source decision is inapplicable')


def build(root: Path, specification: Path, report_dir: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output must be empty: {output}')
    latest = root / 'reports/da-literature/2026-10-21'
    payload_path = latest / 'da-reaction-summary/workbook-data.json'
    provenance_path = latest / 'da-reaction-summary/summary-provenance.json'
    rows = load(payload_path)['sheets'][0]['rows']
    provenance = load(provenance_path)
    for source in provenance['source_files']:
        if sha256(root / source['path']) != source['sha256']:
            raise ValueError('Frozen source hash mismatch')
    observations_path = latest / 'reaction-table-pyrazole-extensions/observations.jsonl'
    import json
    observations = {x['observation_id']: x for x in
                    [json.loads(line) for line in observations_path.read_text().splitlines()]}
    spec = load(specification)
    reviews = {}
    for index, review in enumerate(spec['reviews'], 1):
        if review['catalyst_status'] not in VALID:
            raise ValueError('Unsupported reviewed catalyst status')
        for evidence in review['evidence']:
            if sha256(root / evidence['path']) != evidence['sha256']:
                raise ValueError(f'Review evidence hash mismatch: {evidence["path"]}')
        for key in review['datasets']:
            if key in reviews:
                raise ValueError('Overlapping source review')
            reviews[key] = {**review, 'review_id': f'CAT_{index:02d}'}
    output.mkdir(parents=True, exist_ok=True)
    results = []
    counts = Counter()
    former_pending = Counter()
    by_source = defaultdict(Counter)
    lording_count = 0
    for row, origin in zip(rows, provenance['origin_row_ids'], strict=True):
        if row['data_type'] == 'Source issue':
            continue
        native = observations.get(origin.get('source_id'), {})
        if row['verification_status'] == 'Accepted in prior inventory':
            status = 'retained_previous_uncatalyzed'
            review_id = 'PRIOR_SCREEN'
            reason = 'Retained from the previous noncatalytic subset; no new full-protocol audit claimed.'
        else:
            key = native.get('dataset') or origin.get('sheet')
            if row['record_id'] == 'AZD_thiophene_cascade_19':
                key = row['record_id']
            review = reviews.get(key)
            if review is None:
                raise ValueError(f'Pending source lacks an explicit reviewed decision: {key}')
            status, review_id, reason = review['catalyst_status'], review['review_id'], review['conclusion']
            if key == 'lording_2020_native_TS_scheme_join':
                validate_lording_model(native)
                lording_count += 1
            former_pending[status] += 1
        decision = eligibility(status)
        results.append({**row, 'catalyst_status': status, 'catalyst_only_eligibility': decision,
                        'catalyst_review_id': review_id, 'catalyst_review_reason': reason,
                        'other_evidence_flags_retained': row['evidence_status']})
        counts[decision] += 1
        for source in {parent_identifier(x) for x in identifiers(row['sources'])}:
            by_source[source][decision] += 1
    columns = list(results[0])
    with (output / 'reaction-catalyst-review.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    dump(output / 'source-evidence-reviews.json', spec)
    dump(output / 'source-catalyst-counts.json', {key: dict(value) for key, value in sorted(by_source.items())})
    papers = load(report_dir / 'paper-contributions.json')
    lines = [
        '# Catalyst only review of the DA literature inventory', '',
        'Date: 21 October 2026', '',
        'The current user-authorized inclusion rule excludes catalytic DA only. Concertedness, exact product recovery, '
        'method-specific endpoint geometry and an individual IRC audit are no longer eligibility gates. '
        'Their original flags remain available as data-quality information. A source must still describe a DA '
        'reaction or candidate; this rule does not turn non-DA chemistry into DA data.', '',
        '## Outcome', '',
    ]
    lines += table(['Decision', 'Observation rows'], [
        ['Included data under catalyst-only rule', counts['include_data']],
        ['Of these retained from the previous screen', 37757],
        ['Of these newly admitted former pending observations', sum(former_pending[s] for s in INCLUDED)],
        ['Separate substrate-only reconstructed inputs', counts['candidate_input_only']],
        ['Catalyst status remains unconfirmed', counts['catalyst_confirmation_pending']],
        ['Newly identified catalytic observations in this already screened snapshot', counts['exclude_catalytic']],
    ])
    lines += [
        'The newly admitted observations are accepted only for catalyst eligibility. Missing structures, '
        'uncertain DA intermediate assignment, absent frequency lists or endpoint mapping issues are not '
        'declared solved. No missing products, stereochemistry or performance values were generated.', '',
        '**Computational scope.** A substrate-only computational model can establish that no catalyst is '
        'included in that modeled system. This is not a claim about catalyst-free experimental feasibility. '
        'The 2,165 reconstructed inputs remain candidate inputs rather than completed calculations.', '',
        '**Historical acceptance.** The 37,757 previously accepted observations retain their earlier catalyst screening. '
        'This review does not claim a fresh examination of every one of those experimental protocols.', '',
        '## Source evidence for former pending records', '',
    ]
    evidence_rows = []
    for index, review in enumerate(spec['reviews'], 1):
        evidence_rows.append([f'CAT_{index:02d}', '; '.join(review['datasets']), review['catalyst_status'],
                              review['conclusion'], '; '.join(e['locator'] for e in review['evidence'])])
    lines += table(['Review', 'Source group', 'Catalyst status', 'Conclusion', 'Evidence location'], evidence_rows)
    lines += ['## Per publication counts under the current rule', '',
              'These are linked inventory rows, not additive counts of independent new reactions. '
              'Shared source citations and repeated product stages retain their original provenance.', '']
    contribution_rows = []
    for paper in papers:
        if paper['kind'] != 'publication':
            continue
        key = paper['identifier']
        c = by_source[key]
        contribution_rows.append([f'[{paper["title"]}](https://doi.org/{key})', key,
                                  c['include_data'], c['candidate_input_only'], c['catalyst_confirmation_pending'],
                                  c['exclude_catalytic']])
    lines += table(['Publication', 'DOI', 'Included data rows', 'Reconstructed inputs',
                    'Catalyst confirmation pending', 'Excluded catalytic'], contribution_rows)
    lines += [
        '## What remains unconfirmed', '',
        '- **CIMtools 1,526 rows.** The native RDF has only additive, temperature and logK metadata. '
        'Most additive values identify solvents; missing catalyst fields are not proof of catalyst absence. '
        'The newly acquired primary PDF contains only the first page, not the full seven-page article.',
        '- **Ravasco 490 rows.** The SI is a literature kinetics compilation. Complete upstream experimental '
        'recipes are not present for every row, and some extracted upstream DOI strings remain unresolved.',
        '- **TCO and tetrazine 610 rows.** These include two representations of 305 kinetic conditions. '
        'The author dataset verifies rates and ACN or PBS conditions, but the detailed protocol article is '
        'described as a separate future publication. Catalyst absence is not explicitly established per protocol.',
        '- **Dielectric network 10 rows.** The SI provides cure histories and a network scheme; a complete '
        'preparation protocol sufficient to verify catalyst absence was not recovered.', '',
        'These four groups remain outside the confirmed catalyst-only subset. They are not labeled catalytic. '
        'No catalyst keyword found and no catalyst reported are not treated as equivalent to a complete protocol audit.', '',
        '## Data and traceability', '',
        '[All reaction rows with catalyst decisions](reaction-catalyst-review.csv) | '
        '[Source evidence and hashes](source-evidence-reviews.json) | '
        '[Per-source counts](source-catalyst-counts.json) | [Audit](catalyst-review-audit.json)', '',
        'The existing projection coordinates and molecular source records are unchanged. The figures in the '
        'parent report still display the full recoverable source space, including records with unconfirmed '
        'catalyst status; they must not be interpreted as a plot of the confirmed catalyst-only subset.', '',
    ]
    (output / 'catalyst-only-review.md').write_text('\n'.join(lines))
    audit = {
        'policy': spec['policy'], 'total_reaction_rows': len(results), 'decision_counts': dict(counts),
        'former_pending_status_counts': dict(former_pending),
        'newly_admitted_former_pending': sum(former_pending[s] for s in INCLUDED),
        'original_pending_flags_preserved': True, 'all_native_Lording_TS_compositions_checked': lording_count,
        'source_evidence_hashes_validated': True, 'unreviewed_sources_fail_closed': True,
        'input_bindings': [{'path': str(p.resolve()), 'sha256': sha256(p)}
                           for p in [payload_path, provenance_path, observations_path, specification]],
        'code_sha256': sha256(Path(__file__)),
    }
    dump(output / 'catalyst-review-audit.json', audit)
    print(audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--specification', type=Path, required=True)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.root.resolve(), args.specification.resolve(), args.report_dir.resolve(), args.out.resolve())


if __name__ == '__main__':
    main()
