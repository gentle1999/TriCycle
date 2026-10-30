"""Verify the host service never restarts a mount with unknown or pending writes."""

import importlib.util
import json
from pathlib import Path
from typing import Any

spec = importlib.util.spec_from_file_location("nas_mount_watchdog", Path(__file__).parents[1] / "tools/nas_mount_watchdog.py")
assert spec and spec.loader
watchdog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watchdog)


def test_recovery_requires_confirmed_failure_and_clean_cache() -> None:
    values = dict(mounted=True, local_ok=False, remote_ok=True, failures=3,
                  threshold=3, pending=0, cooldown=False)
    assert watchdog.recovery_action(**values) == "recover"
    for pending in (None, 1):
        assert watchdog.recovery_action(**{**values, "pending": pending}).startswith("recovery-blocked")
    assert watchdog.recovery_action(**{**values, "remote_ok": False}) == "remote-unavailable"
    assert watchdog.recovery_action(**{**values, "failures": 2}) == "waiting-for-confirmation"
    assert watchdog.recovery_action(**{**values, "cooldown": True}) == "recovery-cooldown"
    assert watchdog.recovery_action(**{**values, "local_ok": True}) == "healthy"


def test_cache_metadata_unknown_is_not_clean(tmp_path: Any) -> None:
    assert watchdog.dirty_cache(tmp_path / "absent") is None
    record = tmp_path / "file"
    record.write_text(json.dumps({"Dirty": True}))
    assert watchdog.dirty_cache(tmp_path) == 1
    record.write_text(json.dumps({"Dirty": False}))
    assert watchdog.dirty_cache(tmp_path) == 0
    record.write_text("corrupt")
    assert watchdog.dirty_cache(tmp_path) is None
