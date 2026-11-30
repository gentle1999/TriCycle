"""API-key decision calls must use an explicit child-only credential."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from tricycle_core import record_io as rio
from tricycle_sampling.replay.agent_auth import API_KEY_ENV, child_environment
from tricycle_sampling.replay.agent_records import invoke
from tricycle_sampling.replay.runtime_records import initialize


def test_api_key_mode_requires_explicit_key_without_chatgpt_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match=API_KEY_ENV):
        child_environment({"auth_mode": "api_key"})
    assert child_environment({}) == ("inherit", None)
    with pytest.raises(ValueError, match="auth_mode"):
        child_environment({"auth_mode": "unexpected"})


def test_api_key_reaches_only_decision_child_and_not_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "test-api-key-must-not-be-recorded"
    monkeypatch.setenv(API_KEY_ENV, key)
    monkeypatch.setenv("OPENAI_FEDERATION_RULE_ID", "older-workspace-rule")
    monkeypatch.setenv("OPENAI_IDENTITY_TOKEN_FILE", "/unrelated/token")
    monkeypatch.setenv("CODEX_ACCESS_TOKEN", "older-chatgpt-token")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-platform-key")
    mode, environment = child_environment({"auth_mode": "api_key"})
    assert environment is not None
    assert environment["CODEX_API_KEY"] == key
    assert all(name not in environment for name in (
        API_KEY_ENV, "OPENAI_FEDERATION_RULE_ID", "OPENAI_IDENTITY_TOKEN_FILE",
        "CODEX_ACCESS_TOKEN", "OPENAI_API_KEY",
    ))
    assert os.environ[API_KEY_ENV] == key

    seed = tmp_path / "experiment" / "seed-00"
    seed.mkdir(parents=True)
    initialize(seed)
    directory = seed / "round-0000" / "decision"
    rio.write_json(directory / "task.json", {"round": 0})
    rio.write_json(directory / "response-schema.json", {})
    command = [sys.executable, "-c", """
import json, os, pathlib, sys
output = pathlib.Path(sys.argv[sys.argv.index('--output-last-message') + 1])
output.write_text(json.dumps({'api_key_selected': bool(os.environ.get('CODEX_API_KEY')),
                              'workspace_identity_present': 'OPENAI_FEDERATION_RULE_ID' in os.environ}))
""", "--cd", "logical", "--output-schema", "logical", "--output-last-message", "logical"]
    invoke(directory, "", command, "Decide in English.", timeout=10,
           task_sha256=rio.file_sha256(directory / "task.json"),
           environment=environment, auth_mode=mode)
    assert json.loads(rio.read_text(directory / "response.pending.json")) == {
        "api_key_selected": True, "workspace_identity_present": False,
    }
    assert json.loads(rio.read_text(directory / "agent-launch.json"))["auth_mode"] == "api_key"
    for record in ("agent-launch.json", "agent-inflight.json", "agent-process.json",
                   "agent-exit.json", "agent.log", "agent-events.jsonl"):
        if rio.exists(directory / record):
            assert key.encode() not in rio.read_bytes(directory / record)
