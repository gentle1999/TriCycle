"""Promote completed substrates without reducing class-local diversity floors."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from .screening import _sha256
from .stratified_substrate_selection import _csv, _save


@dataclass(frozen=True)
class SuccessPreservingRequest:
    baseline_dir: str
    candidate_dir: str
    successful_substrates_csv: str
    successful_substrates_sha256: str
    output_dir: str


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def _fingerprint(row: dict[str, str], bits: int):
    fp = DataStructs.ExplicitBitVect(bits)
    for bit in json.loads(row['ecfp6_on_bits']):
        fp.SetBit(int(bit))
    return fp


def _floor(rows: list[dict[str, str]], bits: int) -> float:
    return _fingerprint_floor([_fingerprint(row, bits) for row in rows])


def _fingerprint_floor(fps: list) -> float:
    if len(fps) < 2:
        return 1.0
    return min(1.0 - max(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
               for i in range(1, len(fps)))


def _classified_successes(classification: Path, baseline_report: dict,
                          successes: set[tuple[str, str]], bits: int) -> dict[str, list[dict]]:
    """Read successful candidates only from the baseline's frozen screened pool."""
    report_path = classification / 'classification.json'
    database = classification / 'classified-substrates.sqlite'
    report = json.loads(report_path.read_text())
    bindings = baseline_report['source_bindings']
    for path in (report_path, database):
        if bindings.get(str(path)) != _sha256(path):
            raise ValueError('Candidate classification differs from the frozen baseline source')
    if (report['status'] != 'succeeded' or
            report['version'] != baseline_report['classification_version'] or
            report['screening_rules'] != baseline_report['screening_rules'] or
            report['rdkit_version'] != rdBase.rdkitVersion):
        raise ValueError('Candidate classification protocol differs from baseline')
    excluded: set[tuple[str, str]] = set()
    excluded_path = baseline_report['request'].get('excluded_substrates_csv')
    if excluded_path:
        path = Path(excluded_path)
        if _sha256(path) != baseline_report['request']['excluded_substrates_sha256']:
            raise ValueError('Baseline exclusion binding differs')
        excluded = {(row['role'], row['isomeric_smiles']) for row in _read(path)}
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=3, fpSize=bits,
        includeChirality=baseline_report['fingerprint']['includeChirality'])
    rows: dict[str, list[dict]] = {'ene': [], 'diene': []}
    connection = sqlite3.connect(database.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        for role, identity in sorted(successes - excluded):
            record = connection.execute('SELECT * FROM molecules WHERE role=? AND isomeric_smiles=?',
                                        (role, identity)).fetchone()
            if record is None:
                continue
            molecule = Chem.MolFromSmiles(identity)
            if molecule is None:
                raise ValueError('Classified successful identity failed parsing')
            row = dict(record)
            row.pop('structure_id')
            row.pop('features_json')
            row.update(class_available='', class_quota='', class_seed='', pick_rank='',
                       minimum_distance_to_earlier_picks='', selection_mode='success_candidate',
                       ene_site_count=int(role == 'ene'), diene_site_count=int(role == 'diene'),
                       ecfp6_on_bits=json.dumps(list(generator.GetFingerprint(molecule).GetOnBits()),
                                                separators=(',', ':')),
                       fixed_substrate_id='', screening_reason='accepted')
            rows[role].append(row)
    finally:
        connection.close()
    return rows


def promote_successes(request: SuccessPreservingRequest) -> dict:
    """Keep each baseline class count and its minimum pairwise ECFP distance."""
    baseline, candidates, output = (Path(request.baseline_dir), Path(request.candidate_dir),
                                    Path(request.output_dir))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Promotion output must be empty')
    source_report = json.loads((baseline / 'selection.json').read_text())
    if source_report['status'] != 'succeeded':
        raise ValueError('A successful baseline selection is required')
    if _sha256(Path(request.successful_substrates_csv)) != request.successful_substrates_sha256:
        raise ValueError('Successful substrate CSV checksum mismatch')
    bits = int(source_report['fingerprint']['bits'])
    successful_rows = _read(Path(request.successful_substrates_csv))
    if not all(row['role'] in ('ene', 'diene') and row['isomeric_smiles']
               for row in successful_rows):
        raise ValueError('Successful substrate CSV has invalid role or identity')
    successes = {(row['role'], row['isomeric_smiles']) for row in successful_rows}
    classification_mode = (candidates / 'classification.json').exists()
    if classification_mode:
        candidate_report_path = candidates / 'classification.json'
        classified_candidates = _classified_successes(candidates, source_report, successes, bits)
    else:
        candidate_report_path = candidates / 'selection.json'
        candidate_report = json.loads(candidate_report_path.read_text())
        if candidate_report['status'] != 'succeeded' or (
                candidate_report['fingerprint'] != source_report['fingerprint'] or
                candidate_report['classification_version'] != source_report['classification_version'] or
                candidate_report['screening_rules'] != source_report['screening_rules']):
            raise ValueError('Candidate selection protocol differs from baseline')
    output.mkdir(parents=True, exist_ok=True)
    report = {'schema_version': 'success-preserving-selection-v1', 'status': 'running',
              'request': asdict(request), 'baseline_sha256': _sha256(baseline / 'selection.json'),
              'success_sha256': request.successful_substrates_sha256,
              'candidate_kind': 'classified_pool' if classification_mode else 'selection',
              'candidate_report_sha256': _sha256(candidate_report_path),
              'code_sha256': _sha256(Path(__file__)), 'rdkit_version': rdBase.rdkitVersion,
              'candidate_bindings': {}, 'roles': {}}
    try:
        for role in ('ene', 'diene'):
            baseline_path = baseline / f'selected-{role}.csv'
            if _sha256(baseline_path) != source_report['roles'][role]['selected_sha256']:
                raise ValueError('Selected substrate CSV differs from frozen source')
            base_rows = _read(baseline_path)
            if classification_mode:
                candidate_rows = classified_candidates[role]
                report['candidate_bindings'][str(candidates / 'classified-substrates.sqlite')] = (
                    source_report['source_bindings'][str(candidates / 'classified-substrates.sqlite')])
            else:
                candidate_path = candidates / f'selected-{role}.csv'
                if _sha256(candidate_path) != candidate_report['roles'][role]['selected_sha256']:
                    raise ValueError('Candidate substrate CSV differs from frozen source')
                report['candidate_bindings'][str(candidate_path)] = _sha256(candidate_path)
                candidate_rows = _read(candidate_path)
            grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
            pool: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in base_rows:
                grouped[row['class_id']].append(row)
            for row in candidate_rows:
                if (role, row['isomeric_smiles']) in successes:
                    pool[row['class_id']].append(row)
            promoted: list[dict[str, str]] = []
            class_metrics = []
            swaps = 0
            for class_id in sorted(grouped):
                rows = grouped[class_id]
                floor = _floor(rows, bits)
                current = list(rows)
                current_ids = {row['isomeric_smiles'] for row in current}
                available = sorted((row for row in pool[class_id]
                                    if row['isomeric_smiles'] not in current_ids),
                                   key=lambda row: row['isomeric_smiles'])
                available_fps = {row['isomeric_smiles']: _fingerprint(row, bits)
                                 for row in available}
                for index, outgoing in enumerate(list(current)):
                    if outgoing['selection_mode'] == 'fixed' or (
                            role, outgoing['isomeric_smiles']) in successes:
                        continue
                    best: tuple[float, str, dict[str, str]] | None = None
                    others = [_fingerprint(row, bits) for position, row in enumerate(current)
                              if position != index]
                    other_floor = _fingerprint_floor(others)
                    for incoming in available:
                        replacement = dict(incoming)
                        replacement.update(class_available=outgoing['class_available'],
                                           class_quota=outgoing['class_quota'],
                                           class_seed=outgoing['class_seed'],
                                           pick_rank=outgoing['pick_rank'],
                                           selection_mode='success_swap')
                        candidate_fp = available_fps[incoming['isomeric_smiles']]
                        trial_floor = min(other_floor, 1.0 - max(
                            DataStructs.BulkTanimotoSimilarity(candidate_fp, others))) if others else 1.0
                        if trial_floor + 1e-12 < floor:
                            continue
                        candidate = (trial_floor, incoming['isomeric_smiles'], replacement)
                        if best is None or candidate[0] > best[0] + 1e-12 or (
                                abs(candidate[0] - best[0]) <= 1e-12 and candidate[1] < best[1]):
                            best = candidate
                    if best is not None:
                        current[index] = best[2]
                        available = [row for row in available if row['isomeric_smiles'] != best[1]]
                        swaps += 1
                final_floor = _floor(current, bits)
                if final_floor + 1e-12 < floor or len(current) != len(rows):
                    raise RuntimeError('Class diversity or quota decreased')
                stock = sorted((row for row in current if row['selection_mode'] != 'fixed'),
                               key=lambda row: int(row['pick_rank']))
                prior = []
                for row in stock:
                    fp = _fingerprint(row, bits)
                    row['minimum_distance_to_earlier_picks'] = (
                        '' if not prior else str(1.0 - max(DataStructs.BulkTanimotoSimilarity(fp, prior))))
                    prior.append(fp)
                class_metrics.append({'class_id': class_id, 'baseline_min_distance': floor,
                                      'final_min_distance': final_floor, 'selected': len(rows),
                                      'success_before': sum((role, r['isomeric_smiles']) in successes for r in rows),
                                      'success_after': sum((role, r['isomeric_smiles']) in successes for r in current)})
                promoted.extend(current)
            promoted.sort(key=lambda row: (row['class_id'], int(row['pick_rank']), row['isomeric_smiles']))
            if len(promoted) != len(base_rows) or len({r['isomeric_smiles'] for r in promoted}) != len(base_rows):
                raise RuntimeError('Role selection count or uniqueness changed')
            _csv(output / f'selected-{role}.csv', promoted)
            _csv(output / f'class-diversity-{role}.csv', class_metrics)
            report['roles'][role] = {
                'selected': len(promoted), 'swaps': swaps,
                'successful_baseline': sum((role, r['isomeric_smiles']) in successes for r in base_rows),
                'successful_final': sum((role, r['isomeric_smiles']) in successes for r in promoted),
                'minimum_distance_preserved': True,
                'selected_sha256': _sha256(output / f'selected-{role}.csv')}
        report['status'] = 'succeeded'
        report['outputs'] = {path.name: _sha256(path) for path in sorted(output.glob('*.csv'))}
        _save(output / 'selection.json', report)
        return report
    except BaseException as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        _save(output / 'selection.json', report)
        raise
