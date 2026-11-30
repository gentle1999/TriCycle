"""Resume a frozen substrate QM campaign with bounded PBS stage overlap.

The target run supplies immutable conformer task maps and the existing Gaussian
and ORCA workers. This controller changes only submission cadence.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import shlex
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from . import substrate_qm_staged as staged
from .substrate_qm import _atomic_json, _sha256


def _remote(run_dir: Path, command: str) -> str:
    remote = shlex.join([
        "env", f"PYTHONPATH={staged._pythonpath(run_dir)}", "python3", "-m",
        "tricycle_reactionopt.substrate_qm_waves", command, str(run_dir),
    ])
    return (
        "ssh -o BatchMode=yes -o StrictHostKeyChecking=no tc6000 "
        + shlex.quote(remote) + ' "$CHUNK"'
    )


def prepare(run_dir: Path, target_dir: Path,
            allocation_manifest: Path | None = None) -> None:
    """Bind a read-only task-map snapshot before any replacement submission."""
    if (run_dir / "request.json").exists():
        raise ValueError("wave run is already prepared")
    staged._request(target_dir)
    source_file = ("gaussian-plan.json" if (target_dir / "gaussian-plan.json").exists()
                   else "gaussian-submission.json")
    original = json.loads((target_dir / source_file).read_text())
    if not original["chunks"] or original["task_count"] != sum(
        item["task_count"] for item in original["chunks"]
    ):
        raise ValueError("target task inventory is incomplete")
    cancellation_hash = None
    if source_file == "gaussian-submission.json":
        cancellation_path = target_dir / "throttle-migration-cancellation.json"
        cancellation = json.loads(cancellation_path.read_text())
        if set(cancellation["cancelled_gaussian_arrays"]) != {
            item["gaussian_array"] for item in original["chunks"]
        }:
            raise ValueError("cancelled array IDs differ from original submission")
        cancellation_hash = _sha256(cancellation_path)
    maps = []
    for item in original["chunks"]:
        chunk = item["chunk"]
        path = target_dir / "tasks" / f"gaussian-{chunk:03d}.json"
        mapping = json.loads(path.read_text())
        if len(mapping) != item["task_count"]:
            raise ValueError(f"Gaussian task map differs for chunk {chunk}")
        maps.append({"chunk": chunk, "task_count": len(mapping), "sha256": _sha256(path)})
    allocation = None
    if allocation_manifest is not None:
        allocation = json.loads(allocation_manifest.read_text())
        pbs_chunks = allocation["pbs_chunks"]
        bohr_chunks = allocation["bohr_chunks"]
        if (pbs_chunks != list(range(len(pbs_chunks))) or
                sorted(pbs_chunks + bohr_chunks) != list(range(len(maps))) or
                len(set(pbs_chunks + bohr_chunks)) != len(maps)):
            raise ValueError("PBS and Bohr chunk assignments must cover each chunk once")
        if Path(allocation["target_dir"]).resolve() != target_dir.resolve():
            raise ValueError("allocation targets a different campaign")
        maps = maps[:len(pbs_chunks)]
    run_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(run_dir / "request.json", {
        "schema_version": "substrate-qm-waves-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "target_dir": str(target_dir.resolve()),
        "target_request_sha256": _sha256(target_dir / "request.json"),
        "task_source_file": source_file,
        "task_source_sha256": _sha256(target_dir / source_file),
        "cancellation_sha256": cancellation_hash,
        "source_sha256": _sha256(Path(__file__)),
        "staged_source_sha256": _sha256(Path(staged.__file__)),
        "task_maps": maps,
        "max_new_array_elements": max(item["task_count"] for item in maps),
        "array_slot_limit": None,
        "allocation_manifest": str(allocation_manifest.resolve())
        if allocation_manifest is not None else None,
        "allocation_sha256": _sha256(allocation_manifest)
        if allocation_manifest is not None else None,
    })
    for name, command in (("gaussian-gate", "gaussian-done"),
                           ("orca-gate", "orca-done")):
        (run_dir / f"{name}.pbs").write_text(staged._pbs(
            run_dir, name.replace("-", "_"), 1, "01:00:00", _remote(run_dir, command),
        ))


def _request(run_dir: Path) -> dict[str, Any]:
    request = json.loads((run_dir / "request.json").read_text())
    target = Path(request["target_dir"])
    if _sha256(Path(__file__)) != request["source_sha256"]:
        raise ValueError("wave controller source differs from prepared source")
    if _sha256(Path(staged.__file__)) != request["staged_source_sha256"]:
        raise ValueError("staged worker source differs from prepared source")
    if request.get("allocation_manifest") is not None and _sha256(
        Path(request["allocation_manifest"])
    ) != request["allocation_sha256"]:
        raise ValueError("hybrid allocation changed")
    for filename, key in (("request.json", "target_request_sha256"),
                          (request["task_source_file"], "task_source_sha256")):
        if _sha256(target / filename) != request[key]:
            raise ValueError(f"target {filename} changed")
    if request["cancellation_sha256"] is not None and _sha256(
        target / "throttle-migration-cancellation.json"
    ) != request["cancellation_sha256"]:
        raise ValueError("target cancellation record changed")
    for item in request["task_maps"]:
        path = target / "tasks" / f"gaussian-{item['chunk']:03d}.json"
        if _sha256(path) != item["sha256"]:
            raise ValueError(f"target Gaussian task map {item['chunk']} changed")
    staged._request(target)
    return request


def _progress(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "progress.json"
    return json.loads(path.read_text()) if path.exists() else {"waves": [], "complete": False}


def _save(run_dir: Path, progress: dict[str, Any]) -> None:
    _atomic_json(run_dir / "progress.json", progress)


def _entry(progress: dict[str, Any], chunk: int) -> dict[str, Any] | None:
    return next((item for item in progress["waves"] if item["chunk"] == chunk), None)


def _array_remaining(job_id: str) -> int:
    """Count unfinished PBS elements; a scheduler error must not release work."""
    number = int(job_id.split("[", 1)[0])
    listing = subprocess.run(
        ["qstat", "-t", job_id], capture_output=True, text=True, check=True,
    )
    states = []
    for line in listing.stdout.splitlines():
        if not re.match(rf"^{number}\[\d+\]\.tc6000\s+", line):
            continue
        fields = line.split()
        if len(fields) < 3:
            raise ValueError(f"malformed PBS array element: {line}")
        states.append(fields[-2])
    if not states:
        raise ValueError(f"PBS returned no array elements for {job_id}")
    if any(state not in {"Q", "H", "R", "E", "T", "W", "S", "B", "C", "F"}
           for state in states):
        raise ValueError(f"unknown PBS element state for {job_id}")
    return sum(state not in {"C", "F"} for state in states)


def _original_arrays_inactive(request: dict[str, Any]) -> None:
    if request["task_source_file"] == "gaussian-plan.json":
        return
    target = Path(request["target_dir"])
    old = json.loads((target / request["task_source_file"]).read_text())
    ids = {int(item["gaussian_array"].split("[", 1)[0]) for item in old["chunks"]}
    listing = subprocess.run(["qstat", "-t"], capture_output=True, text=True, check=True)
    for line in listing.stdout.splitlines():
        match = re.match(r"^(\d+)\[\d+\]\.tc6000\s+", line)
        if match and int(match.group(1)) in ids and line.split()[-2] in {"Q", "H", "R", "E"}:
            raise ValueError("original Gaussian arrays are still active")


def _array_inactive(job_id: str) -> None:
    number = int(job_id.split("[", 1)[0])
    listing = subprocess.run(["qstat", "-t"], capture_output=True, text=True, check=True)
    for line in listing.stdout.splitlines():
        match = re.match(r"^(\d+)\[\d+\]\.tc6000\s+", line)
        if match and int(match.group(1)) == number and line.split()[-2] in {
            "Q", "H", "R", "E", "T", "W"
        }:
            raise ValueError(f"array {job_id} has unfinished elements")


def _launch(run_dir: Path, chunk: int) -> dict[str, Any]:
    request = _request(run_dir)
    progress = _progress(run_dir)
    if chunk >= len(request["task_maps"]):
        progress["complete"] = True
        progress["completed_at"] = datetime.now().astimezone().isoformat()
        _save(run_dir, progress)
        return progress
    if chunk:
        previous = _entry(progress, chunk - 1)
        if previous is None or not (previous.get("complete") or previous.get("early_release")):
            raise ValueError("previous wave is not complete")
    _original_arrays_inactive(request)
    item = request["task_maps"][chunk]
    if item["chunk"] != chunk:
        raise ValueError("Gaussian task-map chunks are out of order")
    entry = _entry(progress, chunk)
    if entry is None:
        entry = {"chunk": chunk, "task_count": item["task_count"]}
        progress["waves"].append(entry)
        _save(run_dir, progress)
    if "gaussian_array" not in entry:
        if entry.get("gaussian_submit_intent"):
            raise ValueError("Gaussian submission outcome is unknown; inspect PBS before retry")
        entry["gaussian_submit_intent"] = datetime.now().astimezone().isoformat()
        _save(run_dir, progress)
        target = Path(request["target_dir"])
        entry["gaussian_array"] = staged._submit([
            "qsub", "-v", f"CHUNK={chunk}", "-t", f"0-{item['task_count'] - 1}",
            str(target / "gaussian.pbs"),
        ], target)
        _save(run_dir, progress)
    if "gaussian_gate" not in entry:
        if entry.get("gaussian_gate_intent"):
            raise ValueError("Gaussian gate submission outcome is unknown; inspect PBS")
        entry["gaussian_gate_intent"] = datetime.now().astimezone().isoformat()
        _save(run_dir, progress)
        entry["gaussian_gate"] = staged._submit([
            "qsub", "-v", f"CHUNK={chunk}", "-W",
            f"depend=afteranyarray:{entry['gaussian_array']}",
            str(run_dir / "gaussian-gate.pbs"),
        ], run_dir)
        _save(run_dir, progress)
    return progress


def start(run_dir: Path) -> dict[str, Any]:
    return _launch(run_dir, 0)


def tick(run_dir: Path) -> dict[str, Any]:
    """Release the next Gaussian chunk below 5% unfinished elements."""
    request = _request(run_dir)
    progress = _progress(run_dir)
    for chunk in range(len(request["task_maps"]) - 1):
        entry = _entry(progress, chunk)
        if entry is None or "gaussian_array" not in entry:
            break
        if _entry(progress, chunk + 1) is not None:
            continue
        submitted = entry.get("gaussian_submit_intent")
        if submitted and datetime.now().astimezone() - datetime.fromisoformat(
            submitted
        ) < timedelta(minutes=5):
            break
        remaining = _array_remaining(entry["gaussian_array"])
        entry["gaussian_remaining_at_release_check"] = remaining
        if remaining * 20 >= entry["task_count"]:
            _save(run_dir, progress)
            break
        entry["early_release"] = datetime.now().astimezone().isoformat()
        _save(run_dir, progress)
        progress = _launch(run_dir, chunk + 1)
        break
    return progress


def adopt_first(run_dir: Path, source_wave_dir: Path) -> dict[str, Any]:
    """Attach a queued or running first array without submitting it twice."""
    request = _request(run_dir)
    if (run_dir / "progress.json").exists():
        raise ValueError("replacement wave already has progress")
    old_request = json.loads((source_wave_dir / "request.json").read_text())
    old_progress_path = source_wave_dir / "progress.json"
    old_progress = json.loads(old_progress_path.read_text())
    if Path(old_request["target_dir"]).resolve() != Path(request["target_dir"]).resolve():
        raise ValueError("source wave targets a different campaign")
    if len(old_progress["waves"]) != 1:
        raise ValueError("source wave has already advanced")
    original = old_progress["waves"][0]
    if (original["chunk"] != 0 or
            original["task_count"] != request["task_maps"][0]["task_count"] or
            "orca_array" in original or "gaussian_gate" not in original):
        raise ValueError("source first wave cannot be adopted")
    gate = original["gaussian_gate"]
    state = subprocess.run(["qstat", "-f", gate], capture_output=True,
                           text=True, check=True).stdout
    if not re.search(r"^\s*job_state = H\s*$", state, re.MULTILINE) or not re.search(
        r"^\s*Hold_Types = [a-z]*u[a-z]*\s*$", state, re.MULTILINE
    ):
        raise ValueError("source Gaussian gate must have a user hold")
    _save(run_dir, {"waves": [{
        "chunk": 0, "task_count": original["task_count"],
        "gaussian_array": original["gaussian_array"],
        "adopted_from": str(source_wave_dir.resolve()),
        "source_progress_sha256": _sha256(old_progress_path),
        "source_gaussian_gate": gate,
    }], "complete": False})
    return _launch(run_dir, 0)


def gaussian_done(run_dir: Path, chunk: int) -> dict[str, Any]:
    request = _request(run_dir)
    progress = _progress(run_dir)
    entry = _entry(progress, chunk)
    if entry is None or "gaussian_array" not in entry:
        raise ValueError("Gaussian wave has not been submitted")
    _array_inactive(entry["gaussian_array"])
    target = Path(request["target_dir"])
    receipt = staged.advance_orca(target, chunk)
    entry["orca_receipt"] = f"orca-submission-{chunk:03d}.json"
    if "orca_array" in receipt:
        entry["orca_array"] = receipt["orca_array"]
        _save(run_dir, progress)
        if "orca_gate" not in entry:
            if entry.get("orca_gate_intent"):
                raise ValueError("ORCA gate submission outcome is unknown; inspect PBS")
            entry["orca_gate_intent"] = datetime.now().astimezone().isoformat()
            _save(run_dir, progress)
            entry["orca_gate"] = staged._submit([
                "qsub", "-v", f"CHUNK={chunk}", "-W",
                f"depend=afteranyarray:{receipt['orca_array']}",
                str(run_dir / "orca-gate.pbs"),
            ], run_dir)
            _save(run_dir, progress)
    else:
        entry["complete"] = True
        _save(run_dir, progress)
        return _launch(run_dir, chunk + 1)
    return progress


def orca_done(run_dir: Path, chunk: int) -> dict[str, Any]:
    _request(run_dir)
    progress = _progress(run_dir)
    entry = _entry(progress, chunk)
    if entry is None or "orca_array" not in entry:
        raise ValueError("ORCA wave has not been submitted")
    _array_inactive(entry["orca_array"])
    entry["complete"] = True
    _save(run_dir, progress)
    return _launch(run_dir, chunk + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("run_dir", type=Path)
    prep.add_argument("target_dir", type=Path)
    prep.add_argument("--allocation-manifest", type=Path)
    adopt = sub.add_parser("adopt-first")
    adopt.add_argument("run_dir", type=Path)
    adopt.add_argument("source_wave_dir", type=Path)
    for name in ("start", "status", "tick", "gaussian-done", "orca-done"):
        command = sub.add_parser(name)
        command.add_argument("run_dir", type=Path)
        if name in {"gaussian-done", "orca-done"}:
            command.add_argument("chunk", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run_dir, args.target_dir, args.allocation_manifest)
        return
    if args.command == "status":
        print(json.dumps(_progress(args.run_dir), indent=2))
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.command == "adopt-first":
            result = adopt_first(args.run_dir, args.source_wave_dir)
        elif args.command == "start":
            result = start(args.run_dir)
        elif args.command == "tick":
            result = tick(args.run_dir)
        elif args.command == "gaussian-done":
            result = gaussian_done(args.run_dir, args.chunk)
        else:
            result = orca_done(args.run_dir, args.chunk)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
