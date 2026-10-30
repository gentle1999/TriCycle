#!/usr/bin/env python3
"""Host-local launchd mount health checks and conservative recovery; no task execution."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def command(args: list[str], timeout: float = 15) -> tuple[int, str]:
    """Bound probes, including a filesystem call stuck behind an NFS mount."""
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        output, _ = process.communicate(timeout=timeout)
        return process.returncode, output
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            # A kernel-blocked probe may survive SIGKILL; prevent later probes piling up.
            raise RuntimeError(f"probe-still-running:{process.pid}") from None
        return 124, "probe timed out"


def dirty_cache(metadata_root: Path) -> int | None:
    """Unknown or malformed cache metadata forbids restarting the writer."""
    try:
        if not metadata_root.is_dir():
            return None
        dirty = 0
        for directory, _, names in os.walk(metadata_root, onerror=lambda exc: (_ for _ in ()).throw(exc)):
            for name in names:
                record = json.loads((Path(directory) / name).read_text())
                if type(record.get("Dirty")) is not bool:
                    return None
                dirty += record["Dirty"]
        return dirty
    except (OSError, ValueError):
        return None


def recovery_action(*, mounted: bool, local_ok: bool, remote_ok: bool, failures: int,
                    threshold: int, pending: int | None, cooldown: bool) -> str:
    if mounted and local_ok and remote_ok:
        return "healthy"
    if not remote_ok:
        return "remote-unavailable"
    if failures < threshold:
        return "waiting-for-confirmation"
    if cooldown:
        return "recovery-cooldown"
    if pending is None or pending > 0:
        return "recovery-blocked-pending-or-unknown-writes"
    return "recover"


def check(config: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    now = time.time()
    target = f"gui/{os.getuid()}/{config['mount_label']}"
    state: dict[str, Any] = {"checked_at": now, "last_recovery_at": previous.get("last_recovery_at", 0)}
    blocked_pid = previous.get("blocked_probe_pid")
    if blocked_pid:
        try:
            os.kill(int(blocked_pid), 0)
            return {**previous, "checked_at": now, "status": "probe-still-blocked"}
        except ProcessLookupError:
            pass
    _, mounts = command(["/sbin/mount"])
    mountpoint = Path(config["mountpoint"])
    mounted = f" on {mountpoint} (nfs," in mounts
    probe = str(mountpoint / config["probe_relative"])
    local_ok = False
    probe_started = time.monotonic()
    local_code = None
    if mounted:
        local_code, _ = command([sys.executable, "-c",
                           "import os,sys; p=sys.argv[1]; "
                           "assert os.path.isdir(p); s=os.scandir(p); next(s,None); s.close()", probe],
                           config.get("probe_timeout_seconds", 30))
        local_ok = local_code == 0
    state["local_probe_exit_code"] = local_code
    state["local_probe_elapsed_seconds"] = round(time.monotonic() - probe_started, 3)
    remote_code, _ = command([
        config["rclone"], "lsf", config["remote"] + config["probe_relative"],
        "--config", config["rclone_config"], "--dirs-only", "--max-depth", "1",
        "--contimeout", "5s", "--timeout", "8s", "--retries", "1", "--low-level-retries", "1",
        "--max-duration", "12s",
    ])
    healthy = mounted and local_ok and remote_code == 0
    failures = 0 if healthy else int(previous.get("consecutive_failures", 0)) + 1
    pending = dirty_cache(Path(config["cache_metadata"]))
    action = recovery_action(mounted=mounted, local_ok=local_ok, remote_ok=remote_code == 0,
                             failures=failures, threshold=config.get("failure_threshold", 3),
                             pending=pending, cooldown=now - state["last_recovery_at"] < 600)
    state.update(mounted=mounted, local_read_ok=local_ok, remote_read_ok=remote_code == 0,
                 pending_cache_files=pending, consecutive_failures=failures, status=action)
    if action != "recover":
        return state
    state["last_recovery_at"] = now
    # Never force an unmount, SIGKILL the writer, clear the cache, or touch run files.
    if mounted:
        code, _ = command(["/sbin/umount", str(mountpoint)])
        if code:
            state["status"] = "recovery-blocked-unmount-busy"
            return state
    code, service = command(["/bin/launchctl", "print", target])
    match = re.search(r"^\s*pid = (\d+)$", service, re.MULTILINE)
    if code == 0 and match:
        code, _ = command(["/bin/launchctl", "kill", "SIGTERM", target])
        state["status"] = "graceful-restart-requested" if code == 0 else "restart-request-failed"
    else:
        # Only chmod the local, unmounted directory, with no live mount process.
        _, mounts = command(["/sbin/mount"])
        if f" on {mountpoint} (" in mounts:
            state["status"] = "mount-reappeared"
            return state
        if mountpoint.is_symlink() or not mountpoint.is_dir() or any(mountpoint.iterdir()):
            state["status"] = "recovery-blocked-nonempty-local-mountpoint"
            return state
        mountpoint.chmod(0o555)
        if code != 0:
            code, _ = command(["/bin/launchctl", "bootstrap", f"gui/{os.getuid()}", config["mount_plist"]])
        else:
            code, _ = command(["/bin/launchctl", "kickstart", target])
        state["status"] = "mount-start-requested" if code == 0 else "mount-start-failed"
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    state_dir = Path(config["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / "watchdog.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        state_path = state_dir / "status.json"
        previous = json.loads(state_path.read_text()) if state_path.is_file() else {}
        try:
            state = check(config, previous)
        except RuntimeError as exc:
            state = {**previous, "checked_at": time.time(), "status": "probe-error"}
            if str(exc).startswith("probe-still-running:"):
                state["blocked_probe_pid"] = int(str(exc).split(":")[1])
        except (OSError, ValueError):
            state = {**previous, "checked_at": time.time(), "status": "check-error"}
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)
        if any(state.get(key) != previous.get(key) for key in ("status", "pending_cache_files")):
            print(json.dumps(state), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
