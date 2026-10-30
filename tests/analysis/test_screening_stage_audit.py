"""Prefix counts distinguish source duplicates, stereo variants and site gates."""

import json
from pathlib import Path

import pytest
from tricycle_reactionopt.screening import SubstrateScreeningRequest, screen_substrates

from analysis.literature.screening_stage_audit import audit


def fixture_scan(tmp_path: Path) -> Path:
    source = tmp_path / 'source'
    source.mkdir()
    smiles = ['not-a-smiles', 'C=CBr', 'C=C[NH3+]', '[CH]=C', 'CCO', 'c1ccccc1',
              'C=CC(CC=C)CCC=C', 'c1nncnn1', 'C=CCCC', 'C=CC(C)O',
              'C=C[C@H](C)O', 'C=C', 'C=C', 'C=CC=C', 'C#C', 'C=O',
              'C=C/C=C/c1ccccc1', 'C=C/C=C/OCC=C', 'C=CC(C)C', 'C=CC(C)(C)C',
              'C=C[C@@H](C)O']
    # Duplicate ethene and two stereo-annotation variants cross file boundaries.
    for name, entries in [('a.smi', list(enumerate(smiles, 1))[::2]),
                          ('b.smi', list(enumerate(smiles, 1))[1::2])]:
        (source / name).write_text('smiles zinc_id\n' + ''.join(
            f'{smiles} {index:04}\n' for index, smiles in entries))
    result = screen_substrates(SubstrateScreeningRequest(str(source), input_glob='*.smi'),
                               workdir=tmp_path, output_dir=tmp_path / 'screen')
    return Path(result['output_dir'])


def test_cumulative_counts_use_any_surviving_stereo_entry_and_merge_files(tmp_path):
    screening = fixture_scan(tmp_path)
    serial = audit(screening, tmp_path / 'serial', workers=1)
    parallel = audit(screening, tmp_path / 'parallel', workers=2)
    assert serial['stages'] == parallel['stages']
    assert [row['remaining_records'] for row in serial['stages']] == [
        21, 20, 19, 18, 17, 15, 14, 14, 13, 12, 11, 10, 9, 9]
    assert [row['remaining_connectivities'] for row in serial['stages']] == [
        None, 17, 16, 15, 14, 12, 11, 11, 10, 9, 8, 7, 7, 7]
    assert [row['remaining_stereoisomers'] for row in serial['stages']] == [
        None, 19, 18, 17, 16, 14, 13, 13, 12, 11, 10, 9, 8, 8]
    assert serial['accepted_records_by_role'] == {'ene': 7, 'diene': 2}
    assert serial['accepted_connectivities_by_role'] == {'ene': 5, 'diene': 2}
    assert serial['accepted_stereoisomers_by_role'] == {'ene': 6, 'diene': 2}
    assert serial['all_original_first_outcomes_reproduced']


def test_source_change_fails_and_preserves_partial_audit_status(tmp_path):
    screening = fixture_scan(tmp_path)
    with (tmp_path / 'source/a.smi').open('a') as stream:
        stream.write('C#C changed\n')
    output = tmp_path / 'failed-audit'
    with pytest.raises(ValueError, match='Source changed since screening'):
        audit(screening, output, workers=1)
    assert json.loads((output / 'status.json').read_text())['status'] == 'failed'
    assert not (output / 'stage-counts.json').exists()
