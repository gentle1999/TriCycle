"""Agent telemetry stays diagnostic and never copies credential-bearing config."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from tricycle_core import record_io as rio
from tricycle_sampling.replay.agent_observability import launch_record, summarize_events
from tricycle_sampling.replay.decision import reject


def test_launch_fingerprints_configuration_without_copying_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / 'codex'
    home.mkdir()
    monkeypatch.setenv('CODEX_HOME', str(home))
    config = b'api_key = "never-copy-this-secret"\n'
    (home / 'config.toml').write_bytes(config)
    # A credential file must not even enter the source inventory.
    (home / 'auth.json').write_text('credential-material')
    project = tmp_path / 'project'
    (project / '.codex').mkdir(parents=True)
    (project / 'AGENTS.md').write_text('Project guidance')
    (project / '.codex/hooks.json').write_text('{}')
    argv = ['codex', 'exec', '--cd', str(project), '--model', 'configured-model',
            '--sandbox', 'read-only', '-c', 'model_reasoning_effort="high"',
            '-c', 'api_key="another-secret"']
    record = launch_record(argv, 'fixed prompt', b'{}', 'task-hash')
    serialized = json.dumps(record)
    assert 'never-copy-this-secret' not in serialized
    assert 'another-secret' not in serialized
    assert 'auth.json' not in serialized
    assert record['explicit_settings']['model'] == 'configured-model'
    assert record['prompt_sha256'] == hashlib.sha256(b'fixed prompt').hexdigest()
    fingerprints = {item['path']: item for item in record['config_candidates']}
    assert fingerprints[str(home / 'config.toml')]['sha256'] == hashlib.sha256(config).hexdigest()
    assert str(project / '.codex/hooks.json') in fingerprints
    assert 'not resolved effective' in record['configuration_scope']


def test_event_summary_handles_partial_unknown_and_failed_turns(tmp_path: Path) -> None:
    events = [
        {'type': 'thread.started', 'thread_id': 'session-1'},
        {'type': 'turn.completed', 'usage': {'input_tokens': 20, 'output_tokens': 4}},
        {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'cached_input_tokens': 5}},
        {'type': 'future.event', 'secret': 'not-in-summary'},
        {'type': 'turn.failed', 'error': {'message': 'not-in-summary'}},
        {'type': 'turn.completed', 'usage': {'input_tokens': True, 'output_tokens': -1}},
    ]
    raw = ''.join(json.dumps(event) + '\n' for event in events) + '[]\n{"type":'
    (tmp_path / 'review-agent-events.jsonl').write_text(raw)
    summarize_events(tmp_path, 'review-')
    summary = json.loads((tmp_path / 'review-agent-events-summary.json').read_text())
    assert summary['reported_usage'] == {'input_tokens': 30, 'output_tokens': 4, 'cached_input_tokens': 5}
    assert summary['turns_with_reported_usage'] == 2
    assert summary['invalid_lines'] == 2
    assert summary['event_counts']['turn.failed'] == 1
    assert summary['event_counts']['future.event'] == 1
    assert 'not-in-summary' not in json.dumps(summary)
    assert (tmp_path / 'review-agent-events.jsonl').read_text() == raw


def test_missing_usage_is_unknown_and_rejection_preserves_telemetry(tmp_path: Path) -> None:
    rio.write_json(tmp_path / 'task.json', {'round': 0})
    for prefix in ('', 'review-'):
        rio.write_json(tmp_path / f'{prefix}agent-launch.json', {'task_sha256': 'bound'})
        rio.write_bytes(tmp_path / f'{prefix}agent-events.jsonl', b'{"type":"turn.started"}\n')
        summarize_events(tmp_path, prefix)
        summary = json.loads(rio.read_text(tmp_path / f'{prefix}agent-events-summary.json'))
        assert summary['reported_usage'] is None
    assert reject(tmp_path, 'invalid formula')
    for prefix in ('', 'review-'):
        for name in ('agent-launch.json', 'agent-events.jsonl', 'agent-events-summary.json'):
            assert not rio.exists(tmp_path / (prefix + name))
            assert rio.exists(tmp_path / 'rejected-attempts/0001' / (prefix + name))
