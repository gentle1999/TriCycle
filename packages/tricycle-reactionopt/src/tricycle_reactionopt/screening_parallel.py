"""Process independent source files and merge strict screening in source order."""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

from tricycle_core.errors import InvalidRequestError
from tricycle_core.toml import dump_toml

from .screening import SubstrateScreeningRequest, _screen_substrates_serial, _sha256


def _screen_file(request: SubstrateScreeningRequest, source: Path,
                 relative: str, output: Path) -> dict[str, Any]:
    local = replace(request, source_dir=str(source), input_glob=relative, workers=1)
    return _screen_substrates_serial(local, workdir=source, output_dir=output)


def _merge(shards: list[dict[str, Any]], destination: Path, name: str) -> None:
    """Preserve the serial CSV bytes, including header and record ordering."""
    header = None
    with (destination / name).open('wb') as output:
        for result in shards:
            with (Path(result['output_dir']) / name).open('rb') as stream:
                current = stream.readline()
                if header is None:
                    header = current
                    output.write(current)
                elif current != header:
                    raise ValueError(f'Inconsistent shard schema for {name}')
                shutil.copyfileobj(stream, output)


def screen_parallel(request: SubstrateScreeningRequest, *, workdir: Path,
                    output_dir: Path) -> dict[str, Any]:
    from rdkit import rdBase

    source = Path(request.source_dir)
    source = (workdir / source).resolve() if not source.is_absolute() else source.resolve()
    if not source.is_dir():
        raise InvalidRequestError(f'source_dir does not exist: {source}')
    files = sorted(p for p in source.glob(request.input_glob) if p.is_file())
    if not files:
        raise InvalidRequestError(f'no input files match {source / request.input_glob}')
    if any(not p.resolve().is_relative_to(source) for p in files):
        raise InvalidRequestError('input symlinks must stay within source_dir')
    destination = output_dir / 'screening'
    destination.mkdir(parents=True, exist_ok=False)
    dump_toml(destination / 'request.toml', request.to_dict())
    counts: dict[str, Counter[str]] = {'ene': Counter(), 'diene': Counter()}
    summary: dict[str, Any] = {
        'schema_version': 'tricycle.reactionopt/substrate-screening-v1',
        'status': 'running', 'complete': False, 'source_dir': str(source),
        'input_glob': request.input_glob, 'input_files_discovered': len(files),
        'input_files_processed': 0, 'records_processed': 0,
        'workers': request.workers, 'merge_order': 'sorted source path, then source line',
        'rules': request.rules.to_dict(), 'rdkit_version': rdBase.rdkitVersion,
        'rules_sha256': hashlib.sha256(
            json.dumps(request.rules.to_dict(), sort_keys=True).encode()).hexdigest(),
        'implementation_sha256': {p.name: _sha256(p) for p in (
            Path(__file__), Path(__file__).with_name('screening.py'),
            Path(__file__).with_name('screening_rules.py'))},
    }
    dump_toml(destination / 'summary.toml', summary)
    results: dict[int, dict[str, Any]] = {}
    try:
        with ProcessPoolExecutor(max_workers=request.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            pending = {
                pool.submit(_screen_file, request, source, str(path.relative_to(source)),
                            destination / 'shards' / f'{index:06}'): index
                for index, path in enumerate(files)
            }
            for future in as_completed(pending):
                index = pending[future]
                try:
                    result = future.result()
                except BaseException:
                    for queued in pending:
                        queued.cancel()
                    summary['failed_source_file'] = str(files[index].relative_to(source))
                    raise
                if not result['complete']:
                    raise ValueError('Parallel full-file screening returned a partial shard')
                results[index] = result
                for role in counts:
                    counts[role].update(result['counts'][role])
                summary.update(input_files_processed=len(results),
                               records_processed=sum(counts['ene'].values()),
                               counts={role: dict(value) for role, value in counts.items()})
                dump_toml(destination / 'summary.toml', summary)
        ordered = [results[i] for i in range(len(files))]
        for name in ('ene.csv', 'diene.csv', 'inputs.csv'):
            _merge(ordered, destination, name)
        # A successful merge must retain every source and every processed record.
        with (destination / 'inputs.csv').open(newline='') as stream:
            inventory = list(csv.DictReader(stream))
        if len(inventory) != len(files) or sum(int(r['records']) for r in inventory) != summary['records_processed']:
            raise ValueError('Merged source inventory is incomplete')
        summary.update(status='succeeded', complete=True, output_sha256={
            name: _sha256(destination / name) for name in ('ene.csv', 'diene.csv', 'inputs.csv')})
    except BaseException as error:
        summary.update(status='failed', complete=False, error_type=type(error).__name__, error=str(error))
        dump_toml(destination / 'summary.toml', summary)
        raise
    dump_toml(destination / 'summary.toml', summary)
    return {**summary, 'output_dir': str(destination)}
