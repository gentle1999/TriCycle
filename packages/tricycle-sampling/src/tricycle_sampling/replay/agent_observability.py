"""Diagnostic evidence for decision calls; never an acceptance or retry policy."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from tricycle_core import record_io as rio


def launch_record(argv: list[str], prompt: str, schema: bytes, task_sha256: str,
                  *, auth_mode: str = "inherit") -> dict[str, Any]:
    """Record explicit settings and config fingerprints without reading credentials.

    Candidate config files are not proof of the runtime's effective configuration.
    Do not serialize file contents, arbitrary overrides, or environment values.
    """
    settings: dict[str, str] = {}
    workdir = Path.cwd()
    for index, arg in enumerate(argv[:-1]):
        value = argv[index + 1]
        if arg in {"--model", "--sandbox", "--profile"}:
            settings[arg[2:]] = value
        elif arg == "--cd":
            workdir = Path(value).resolve()
        elif arg in {"-c", "--config"}:
            key, separator, setting = value.partition("=")
            if separator and key in {
                "model_reasoning_effort", "features.shell_tool", "features.unified_exec",
                "features.sleep_tool", "web_search",
            }:
                settings[key] = setting
    home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    sources = [home / "config.toml", home / "hooks.json", home / "AGENTS.md"]
    for parent in reversed((workdir, *workdir.parents)):
        sources.extend((parent / ".codex/config.toml", parent / ".codex/hooks.json",
                        parent / "AGENTS.md", parent / "AGENTS.override.md"))
    fingerprints: list[dict[str, str]] = []
    for path in dict.fromkeys(sources):
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            continue
        except OSError as exc:
            fingerprints.append({"path": str(path), "read_error": type(exc).__name__})
        else:
            fingerprints.append({"path": str(path), "sha256": hashlib.sha256(data).hexdigest()})
    return {
        "schema": "tricycle.decision-agent-launch/v1",
        "auth_mode": auth_mode,
        "task_sha256": task_sha256,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "response_schema_sha256": hashlib.sha256(schema).hexdigest(),
        "executable": shutil.which(argv[0]),
        "work_directory": str(workdir),
        "explicit_settings": settings,
        "config_candidates": fingerprints,
        "configuration_scope": "Candidate file fingerprints, not resolved effective configuration; "
        "managed settings, plugins, skills, hook scripts and credentials are not inventoried.",
    }


def summarize_events(directory: Path, prefix: str) -> None:
    """Summarize available JSONL, including partial failed calls and unknown events.

    Raw events remain authoritative diagnostic evidence. Missing usage is unknown,
    not zero. A completed turn does not imply an accepted scientific response.
    """
    path = directory / f"{prefix}agent-events.jsonl"
    if not rio.exists(path):
        return
    counts: dict[str, int] = {}
    thread_ids: list[str] = []
    usage: dict[str, int] = {}
    usage_turns = 0
    invalid_lines = 0
    last_turn_event: str | None = None
    with rio.open(path, "rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                invalid_lines += 1
                continue
            if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                invalid_lines += 1
                continue
            kind = event["type"]
            counts[kind] = counts.get(kind, 0) + 1
            if kind == "thread.started":
                thread = event.get("thread_id")
                if isinstance(thread, str) and thread not in thread_ids:
                    thread_ids.append(thread)
            if kind in {"turn.started", "turn.completed", "turn.failed"}:
                last_turn_event = kind
            values = event.get("usage")
            if kind == "turn.completed" and isinstance(values, dict):
                reported = False
                for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
                    value = values.get(key)
                    if type(value) is int and value >= 0:
                        usage[key] = usage.get(key, 0) + value
                        reported = True
                usage_turns += int(reported)
    rio.write_json(directory / f"{prefix}agent-events-summary.json", {
        "schema": "tricycle.decision-agent-events/v1", "thread_ids": thread_ids,
        "event_counts": counts, "last_turn_event": last_turn_event,
        "reported_usage": usage or None, "turns_with_reported_usage": usage_turns,
        "invalid_lines": invalid_lines, "scientific_acceptance": "not_assessed",
    })
