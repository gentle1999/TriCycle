"""Complete-pool classification conserves stereo, source counts and frozen inputs."""

import csv
import gzip
import hashlib
import sqlite3

import pytest
from tricycle_reactionopt.classify_substrates import ClassificationRequest, classify
from tricycle_reactionopt.screening import SubstrateScreeningRequest, screen_substrates
from tricycle_reactionopt.substrate_selection import SubstrateSelectionRequest, select


def build_pool(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    molecules = ['C=C[C@H](F)Cl', 'C=C[C@@H](F)Cl', 'C/C=C/C', 'C/C=C\\C',
                 'C=C[C@H](F)Cl', 'C=CC=C', 'C1C=CC=C1']
    (source / 's.smi').write_text('smiles zinc_id\n' + ''.join(
        f'{s} {i}\n' for i, s in enumerate(molecules)))
    screening = screen_substrates(SubstrateScreeningRequest(str(source), input_glob='*.smi'),
                                 workdir=tmp_path, output_dir=tmp_path / 'screen')
    pool = tmp_path / 'pool'
    select(SubstrateSelectionRequest(screening['output_dir'], str(pool), ene_count=4,
                                     diene_count=2, n_init=1))
    return pool


def test_serial_and_parallel_classification_preserve_every_isomer_and_source_row(tmp_path):
    pool = build_pool(tmp_path)
    original = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in pool.glob('selected-*.csv')}
    reports = []
    for workers in [1, 2]:
        output = tmp_path / f'classified-{workers}'
        report = classify(ClassificationRequest(str(pool), str(output), workers=workers, batch_size=2))
        assert report['status'] == 'succeeded'
        assert report['roles']['ene']['classified_stereoisomers'] == 4
        assert report['roles']['ene']['source_records'] == 5
        assert report['roles']['diene']['classified_stereoisomers'] == 2
        with gzip.open(output / 'classified-ene.csv.gz', 'rt') as stream:
            rows = list(csv.DictReader(stream))
        assert len({row['isomeric_smiles'] for row in rows}) == 4
        assert len({row['connectivity_smiles'] for row in rows}) == 2
        with (output / 'class-counts.csv').open() as stream:
            counts = list(csv.DictReader(stream))
        assert len(counts) == 792
        assert sum(int(r['stereoisomers']) for r in counts) == 6
        assert sum(int(r['source_records']) for r in counts) == 7
        conn = sqlite3.connect(output / 'classified-substrates.sqlite')
        assert conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert conn.execute('SELECT COUNT(*) FROM molecules').fetchone()[0] == 6
        conn.close()
        reports.append((rows, counts))
    assert reports[0] == reports[1]
    assert original == {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in pool.glob('selected-*.csv')}


def test_rejects_overwriting_an_existing_classification(tmp_path):
    out = tmp_path / 'occupied'
    out.mkdir()
    (out / 'evidence').write_text('preserve')
    with pytest.raises(FileExistsError):
        classify(ClassificationRequest('missing-pool', str(out)))
    assert (out / 'evidence').read_text() == 'preserve'


@pytest.mark.parametrize('workers', [1, 2])
def test_direct_screening_input_applies_fluoroalkyl_gate_before_classification(tmp_path, workers):
    source = tmp_path / 'stock'
    source.mkdir()
    molecules = ['C=C[C@H](F)Cl', 'C=C[C@@H](F)Cl', 'C=CC(F)(F)C(F)(F)F',
                 'C=CC(F)(F)C(F)(F)C(F)(F)F', 'C=CC=C',
                 'C=C/C=C/C(F)(F)C(F)(F)C(F)(F)F']
    (source / 's.smi').write_text('smiles zinc_id\n' + ''.join(
        f'{smiles} ZINC{i:06}\n' for i, smiles in enumerate(molecules)))
    scan = screen_substrates(SubstrateScreeningRequest(str(source), input_glob='*.smi'),
                             workdir=tmp_path, output_dir=tmp_path / 'scan')
    assert scan['counts']['ene']['long_terminal_alkyl'] == 2
    output = tmp_path / 'classes'
    report = classify(ClassificationRequest(screening_dir=scan['output_dir'],
        output_dir=str(output), workers=workers, batch_size=2))
    assert report['input_mode'] == 'complete-strict-screening'
    assert report['representative_selection_performed'] is False
    assert report['selection_freeze_sha256'] is None
    assert report['roles']['ene']['classified_stereoisomers'] == 3
    assert report['roles']['diene']['classified_stereoisomers'] == 1
    with sqlite3.connect(output / 'classified-substrates.sqlite') as conn:
        rows = conn.execute('SELECT zinc_id,isomeric_smiles FROM molecules ORDER BY zinc_id').fetchall()
    assert [r[0] for r in rows] == ['ZINC000000', 'ZINC000001', 'ZINC000002', 'ZINC000004']
    assert sum('@' in r[1] for r in rows) == 2
    assert not list(output.glob('selected-*.csv'))


def test_classification_requires_exactly_one_input_kind():
    with pytest.raises(ValueError, match='exactly one'):
        ClassificationRequest(output_dir='output')
    with pytest.raises(ValueError, match='exactly one'):
        ClassificationRequest(pool_dir='pool', screening_dir='screening', output_dir='output')


@pytest.mark.parametrize('options', [{'workers': True}, {'workers': 0}, {'batch_size': 0},
                                     {'batch_size': 10001}])
def test_request_bounds_are_validated(options):
    with pytest.raises(ValueError):
        ClassificationRequest('pool', 'out', **options)
