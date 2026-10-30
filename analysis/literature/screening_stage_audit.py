"""Count cumulative stock-screening stages without changing admission rules."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, rdBase
from tricycle_reactionopt import substrate_selection as identity_module
from tricycle_reactionopt.screening_rules import ScreeningRules, SubstrateScreener
from tricycle_reactionopt.substrate_selection import connectivity, stereoisomer_identity

STAGES = (
    ('input', 'Input source records'),
    ('R01', 'Valid molecular graph'),
    ('R02', 'Allowed elements'),
    ('R03', 'Zero total formal charge'),
    ('R04', 'No explicit radical electrons'),
    ('R05/R06', 'At least one raw supported ene/diene site; nitriles are substituents only'),
    ('R10', 'At least one site remains after excluding benzene-ring reaction bonds'),
    ('R09', 'Apply D-type diene path exclusion; remaining ene sites can retain the molecule'),
    ('R11a', 'Inequivalent independent ene site classes within the configured limit'),
    ('R11b', 'Inequivalent accepted diene classes within the configured limit'),
    ('R11c', 'Total inequivalent ene plus diene classes within the configured limit'),
    ('R07', 'Terminal saturated acyclic C/H/F branch rooted radius within the configured limit'),
    ('R08', 'Specified ZINC stereochemistry'),
    ('R12', 'Exclusive ene/diene role assignment'),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + '\n')


def classify(smiles: str, screener: SubstrateScreener) -> tuple[int, str, str, str, str]:
    """Map authoritative first outcomes onto an explanatory prefix order.

    The runtime combines raw matching, benzene exclusion and D-site checks.
    Only molecules with no surviving runtime site need a raw-query diagnostic
    to separate raw-site absence from benzene-only handles. No eligibility
    decision or chemical predicate is reimplemented here.
    """
    with rdBase.BlockLogs():
        decision = screener.evaluate(smiles)
    er, dr = decision.ene_reason, decision.diene_reason
    if er == 'invalid_smiles':
        return 0, '', '', er, dr
    molecule = None
    canonical = decision.canonical_smiles
    if not canonical:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError('Runtime decision and graph parsing disagree')
        canonical = Chem.MolToSmiles(molecule, isomericSmiles=True)
    key = connectivity(canonical)
    isomer = stereoisomer_identity(canonical)
    if er == 'accepted' or dr == 'accepted':
        return len(STAGES) - 1, key, isomer, er, dr
    levels = {'disallowed_element': 1, 'net_charge': 2, 'radical': 3,
              'too_many_ene_sites': 7, 'too_many_diene_sites': 8,
              'too_many_total_sites': 9,
              'long_terminal_alkyl': 10, 'unspecified_stereo': 11}
    if er in levels:
        return levels[er], key, isomer, er, dr
    if er == dr == 'no_reactive_substructure':
        matching = Chem.MolFromSmiles(canonical)
        Chem.Kekulize(matching)
        raw = any(matching.HasSubstructMatch(query)
                  for query in (screener.ene, screener.alkyne, screener.diene))
        return (5 if raw else 4), key, isomer, er, dr
    raise ValueError(f'Unhandled authoritative outcomes: {er}, {dr}')


def process_file(source: str, relative: str, rules: dict, expected: dict) -> dict:
    screener = SubstrateScreener(ScreeningRules.from_mapping(rules))
    cached = lru_cache(maxsize=25000)(lambda value: classify(value, screener))
    counts = {'ene': Counter(), 'diene': Counter()}
    histogram = [0] * len(STAGES)
    molecules: dict[str, int] = {}
    stereoisomers: dict[str, int] = {}
    digest = hashlib.sha256()
    records = 0
    with (Path(source) / relative).open('rb') as stream:
        header = stream.readline()
        digest.update(header)
        if header.decode('utf-8-sig').split() != ['smiles', 'zinc_id']:
            raise ValueError(f'Invalid source header: {relative}')
        for raw in stream:
            digest.update(raw)
            if not raw.strip():
                continue
            fields = raw.decode().split()
            if len(fields) != 2:
                raise ValueError(f'Invalid source row: {relative}')
            level, key, isomer, er, dr = cached(fields[0])
            records += 1
            histogram[level] += 1
            counts['ene'][er] += 1
            counts['diene'][dr] += 1
            if key:
                mask = (1 if er == 'accepted' else 0) | (2 if dr == 'accepted' else 0)
                for target, identity in [(molecules, key), (stereoisomers, isomer)]:
                    prior = target.get(identity, 0)
                    target[identity] = (max(level, prior >> 2) << 2) | (prior & 3) | mask
    if records != int(expected['records']) or digest.hexdigest() != expected['sha256']:
        raise ValueError(f'Source changed since screening: {relative}')
    return {'path': relative, 'records': records, 'sha256': digest.hexdigest(),
            'histogram': histogram, 'counts': {r: dict(v) for r, v in counts.items()},
            'molecules': molecules, 'stereoisomers': stereoisomers}


def audit(screening: Path, output: Path, *, workers: int = 16,
          selection: Path | None = None) -> dict:
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError('workers must be an integer from 1 to 64')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Stage audit output must be empty')
    original = tomllib.loads((screening / 'summary.toml').read_text())
    if original['status'] != 'succeeded' or not original['complete']:
        raise ValueError('Stage audit requires complete successful screening')
    if rdBase.rdkitVersion != original['rdkit_version']:
        raise ValueError('RDKit version differs from the original scan')
    rules = ScreeningRules.from_mapping(original['rules'])
    import tricycle_reactionopt.screening_rules as runtime

    if sha256(Path(runtime.__file__)) != original['implementation_sha256']['screening_rules.py']:
        raise ValueError('Runtime screening predicates changed since the source scan')
    if sha256(screening / 'inputs.csv') != original['output_sha256']['inputs.csv']:
        raise ValueError('Source inventory changed since screening')
    with (screening / 'inputs.csv').open(newline='') as stream:
        inputs = list(csv.DictReader(stream))
    output.mkdir(parents=True, exist_ok=True)
    histogram = [0] * len(STAGES)
    counts = {'ene': Counter(), 'diene': Counter()}
    molecules: dict[str, int] = {}
    stereoisomers: dict[str, int] = {}
    processed = []
    state = {'status': 'running', 'input_files': len(inputs), 'files_processed': 0,
             'records_processed': 0, 'rules': rules.to_dict(), 'workers': workers}
    save(output / 'status.json', state)

    def consume(result: dict) -> None:
        for i, count in enumerate(result['histogram']):
            histogram[i] += count
        for role in counts:
            counts[role].update(result['counts'][role])
        for target, name in [(molecules, 'molecules'), (stereoisomers, 'stereoisomers')]:
            for key, packed in result.pop(name).items():
                prior = target.get(key, 0)
                target[key] = (max(packed >> 2, prior >> 2) << 2) | ((packed | prior) & 3)
        processed.append(result)
        state.update(files_processed=len(processed), records_processed=sum(histogram))
        save(output / 'status.json', state)
        print(f"Audited {len(processed)}/{len(inputs)} files; {sum(histogram):,} records", flush=True)

    try:
        if workers == 1:
            for row in inputs:
                consume(process_file(original['source_dir'], row['path'], rules.to_dict(), row))
        else:
            with ProcessPoolExecutor(max_workers=workers,
                                     mp_context=multiprocessing.get_context('spawn')) as pool:
                pending = {pool.submit(process_file, original['source_dir'], row['path'],
                                       rules.to_dict(), row): row['path'] for row in inputs}
                for future in as_completed(pending):
                    pending.pop(future)
                    consume(future.result())
        if sum(histogram) != original['records_processed']:
            raise ValueError('Replayed source record count differs from the original scan')
        for role in counts:
            if dict(counts[role]) != original['counts'][role]:
                raise ValueError(f'Replayed {role} first outcomes differ from the original scan')
        unique_histogram = [0] * len(STAGES)
        unique_roles = {'ene': 0, 'diene': 0}
        for packed in molecules.values():
            unique_histogram[packed >> 2] += 1
            if packed & 3 == 3:
                raise ValueError('Accepted roles overlap at connectivity identity')
            unique_roles['ene'] += bool(packed & 1)
            unique_roles['diene'] += bool(packed & 2)
        isomer_histogram = [0] * len(STAGES)
        isomer_roles = {'ene': 0, 'diene': 0}
        for packed in stereoisomers.values():
            isomer_histogram[packed >> 2] += 1
            if packed & 3 == 3:
                raise ValueError('Accepted roles overlap at stereoisomer identity')
            isomer_roles['ene'] += bool(packed & 1)
            isomer_roles['diene'] += bool(packed & 2)
        binding = None
        if selection is not None:
            frozen = json.loads((selection / 'selection.json').read_text())
            if frozen['status'] != 'succeeded':
                raise ValueError('Selection is not complete')
            if frozen['code_sha256'] != sha256(Path(identity_module.__file__)):
                raise ValueError('Connectivity identity implementation changed since selection')
            for role in unique_roles:
                if unique_roles[role] != frozen['roles'][role]['eligible_connectivity_count']:
                    raise ValueError(f'Replayed {role} connectivity pool differs from the frozen pool')
                if isomer_roles[role] != frozen['roles'][role]['eligible_stereoisomer_count']:
                    raise ValueError(f'Replayed {role} stereoisomer pool differs from the frozen pool')
            binding = {'path': str((selection / 'selection.json').resolve()),
                       'sha256': sha256(selection / 'selection.json'),
                       'selection_freeze_sha256': frozen['freeze_sha256']}
        stages = [{'rule': rule, 'condition': description,
                   'remaining_records': sum(histogram[i:]),
                   'remaining_connectivities': sum(unique_histogram[i:]) if i else None,
                   'remaining_stereoisomers': sum(isomer_histogram[i:]) if i else None}
                  for i, (rule, description) in enumerate(STAGES)]
        report = {'status': 'succeeded', 'rules': rules.to_dict(), 'stages': stages,
                  'accepted_records_by_role': {role: counts[role]['accepted'] for role in counts},
                  'accepted_connectivities_by_role': unique_roles,
                  'accepted_stereoisomers_by_role': isomer_roles,
                  'stereoisomer_identity': 'Canonical isomeric SMILES; specified stereo retained; maps ignored',
                  'unique_identity': 'Stereo removed; charge, isotopes, fragments and bond orders retained',
                  'unique_stage_survival': 'A connectivity survives if any actual source entry passes the prefix',
                  'diagnostic_order_note': 'Raw matching, benzene exclusion and D-site checks split the runtime combined site gate; all later first outcomes match the original execution order.',
                  'D_site_union_note': 'A blocked diene still has allowed ene bonds; R09 alone cannot remove a molecule from the combined ene/diene union. Later independent ene limits still apply.',
                  'source_summary': {'path': str((screening / 'summary.toml').resolve()),
                                     'sha256': sha256(screening / 'summary.toml')},
                  'runtime_predicates_sha256': sha256(Path(runtime.__file__)),
                  'connectivity_implementation_sha256': sha256(Path(identity_module.__file__)),
                  'audit_code_sha256': sha256(Path(__file__)), 'rdkit_version': rdBase.rdkitVersion,
                  'selection_binding': binding, 'all_original_first_outcomes_reproduced': True,
                  'all_input_hashes_verified': True}
        save(output / 'stage-counts.json', report)
        with (output / 'stage-counts.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(stages[0]))
            writer.writeheader()
            writer.writerows(stages)
        save(output / 'file-audit.json', sorted(processed, key=lambda row: row['path']))
        state.update(status='succeeded', accepted_records_by_role=report['accepted_records_by_role'],
                     accepted_connectivities_by_role=unique_roles,
                     accepted_stereoisomers_by_role=isomer_roles)
        save(output / 'status.json', state)
        return report
    except BaseException as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error))
        save(output / 'status.json', state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screening', type=Path, required=True)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    audit(args.screening, args.out, workers=args.workers, selection=args.selection)


if __name__ == '__main__':
    main()
