"""Run frozen substrate conformers on one Bohr CPU worker.

Each task performs the campaign's Gaussian optimization and frequency gate,
then runs its ORCA single point only when Gaussian passes that gate.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

from . import substrate_qm as protocol


def _record(path: Path, payload: dict[str, Any]) -> None:
    protocol._atomic_json(path, payload)


def _task(payload: dict[str, Any]) -> None:
    required = {"index", "conformer", "name", "charge", "multiplicity",
                "coordinates", "sampling_sha256"}
    if set(payload) != required:
        raise ValueError("Bohr task fields differ from the frozen task contract")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", payload["name"]) or ".." in payload["name"]:
        raise ValueError("unsafe conformer name")
    if not payload["coordinates"]:
        raise ValueError("conformer has no coordinates")


def run_task(payload: dict[str, Any], results: Path) -> dict[str, Any]:
    """Run one conformer, preserving rejected and incomplete outcomes."""
    _task(payload)
    name = payload["name"]
    destination = results / name
    destination.mkdir(parents=True, exist_ok=True)
    status_path = destination / "status.json"
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        if previous.get("complete"):
            return previous
    status: dict[str, Any] = {
        "schema_version": "substrate-qm-bohr-task-v1",
        "index": payload["index"], "conformer": payload["conformer"],
        "name": name, "sampling_sha256": payload["sampling_sha256"],
        "gaussian": "pending", "orca": "not_started", "complete": False,
    }
    _record(status_path, status)
    try:
        gaussian = shutil.which("g16")
        orca = shutil.which("orca")
        if not gaussian or not orca:
            raise RuntimeError("g16 and orca must both be on PATH")
        with tempfile.TemporaryDirectory(prefix=f"substrate-qm-{name}-", dir="/tmp") as temp:
            scratch = Path(temp)
            gjf = scratch / f"{name}.gjf"
            gjf.write_text(protocol.gaussian_input(
                name, payload["charge"], payload["multiplicity"],
                payload["coordinates"],
            ))
            shutil.copy2(gjf, destination / gjf.name)
            log = scratch / f"{name}.log"
            with gjf.open() as input_stream, log.open("w") as output_stream:
                code = subprocess.run(
                    [gaussian], cwd=scratch, stdin=input_stream, stdout=output_stream,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "GAUSS_SCRDIR": str(scratch)}, check=False,
                ).returncode
            shutil.copy2(log, destination / log.name)
            status["gaussian_exit_code"] = code
            status["gaussian_log_sha256"] = protocol._sha256(destination / log.name)
            try:
                if code:
                    raise ValueError(f"Gaussian exit code {code}")
                frequencies, optimized = protocol.validate_gaussian(
                    log.read_text(errors="replace"), len(payload["coordinates"]),
                )
                status["gaussian"] = "accepted"
                status["minimum_frequency_cm-1"] = min(frequencies)
            except ValueError as exc:
                status["gaussian"] = "rejected"
                status["gaussian_reason"] = str(exc)
                status["complete"] = True
                return status
            inp = scratch / f"{name}.inp"
            inp.write_text(protocol.orca_input(
                payload["charge"], payload["multiplicity"], optimized,
            ))
            shutil.copy2(inp, destination / inp.name)
            output = scratch / f"{name}.orcaout"
            with output.open("w") as stream:
                code = subprocess.run(
                    [orca, inp.name], cwd=scratch, stdout=stream,
                    stderr=subprocess.STDOUT, env={**os.environ, **protocol.ORCA_MPI_ENV},
                    check=False,
                ).returncode
            shutil.copy2(output, destination / output.name)
            status["orca_exit_code"] = code
            try:
                if code:
                    raise ValueError(f"ORCA exit code {code}")
                status["orca_energy_hartree"] = protocol.validate_orca(
                    output.read_text(errors="replace")
                )
                status["orca"] = "accepted"
            except ValueError as exc:
                status["orca"] = "rejected"
                status["orca_reason"] = str(exc)
            status["complete"] = True
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        status["updated_at"] = datetime.now().astimezone().isoformat()
        _record(status_path, status)
    return status


def run_reused_gaussian_task(payload: dict[str, Any], results: Path) -> dict[str, Any]:
    """Run ORCA from an independently validated Gaussian output."""
    reuse = payload.get("gaussian_reuse")
    base = {key: value for key, value in payload.items() if key != "gaussian_reuse"}
    _task(base)
    if not isinstance(reuse, dict) or set(reuse) != {
        "optimized_coordinates", "minimum_frequency_cm-1",
        "gaussian_log_sha256", "source_job_id",
    }:
        raise ValueError("Gaussian reuse provenance is incomplete")
    optimized = reuse["optimized_coordinates"]
    if len(optimized) != len(payload["coordinates"]):
        raise ValueError("reused Gaussian atom count differs from the original")
    if any(len(atom) != 4 or atom[0] != original[0]
           for atom, original in zip(optimized, payload["coordinates"], strict=True)):
        raise ValueError("reused Gaussian atom order differs from the original")
    if reuse["minimum_frequency_cm-1"] <= 0:
        raise ValueError("reused Gaussian has a nonpositive frequency")
    if not re.fullmatch(r"[0-9a-f]{64}", reuse["gaussian_log_sha256"]):
        raise ValueError("reused Gaussian log hash is invalid")
    name = payload["name"]
    destination = results / name
    destination.mkdir(parents=True, exist_ok=True)
    status_path = destination / "status.json"
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        if previous.get("complete"):
            return previous
    status: dict[str, Any] = {
        "schema_version": "substrate-qm-bohr-task-v1",
        "index": payload["index"], "conformer": payload["conformer"],
        "name": name, "sampling_sha256": payload["sampling_sha256"],
        "gaussian": "accepted", "gaussian_reused": True,
        "gaussian_log_sha256": reuse["gaussian_log_sha256"],
        "source_gaussian_job_id": reuse["source_job_id"],
        "minimum_frequency_cm-1": reuse["minimum_frequency_cm-1"],
        "orca": "pending", "complete": False,
    }
    _record(status_path, status)
    try:
        orca = shutil.which("orca")
        if not orca:
            raise RuntimeError("orca must be on PATH")
        with tempfile.TemporaryDirectory(prefix=f"substrate-qm-{name}-", dir="/tmp") as temp:
            scratch = Path(temp)
            inp = scratch / f"{name}.inp"
            inp.write_text(protocol.orca_input(
                payload["charge"], payload["multiplicity"], optimized,
            ))
            shutil.copy2(inp, destination / inp.name)
            output = scratch / f"{name}.orcaout"
            with output.open("w") as stream:
                code = subprocess.run(
                    [orca, inp.name], cwd=scratch, stdout=stream,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, **protocol.ORCA_MPI_ENV}, check=False,
                ).returncode
            shutil.copy2(output, destination / output.name)
            status["orca_exit_code"] = code
            try:
                if code:
                    raise ValueError(f"ORCA exit code {code}")
                status["orca_energy_hartree"] = protocol.validate_orca(
                    output.read_text(errors="replace")
                )
                status["orca"] = "accepted"
            except ValueError as exc:
                status["orca"] = "rejected"
                status["orca_reason"] = str(exc)
            status["complete"] = True
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        status["updated_at"] = datetime.now().astimezone().isoformat()
        _record(status_path, status)
    return status


def run_partition(spec_path: Path, results: Path) -> dict[str, Any]:
    """Process one immutable worker partition and keep per-task failures."""
    spec = tomllib.loads(spec_path.read_text())
    partition = spec_path.parent.parent / "common" / spec["partition_file"]
    data = json.loads(partition.read_text())
    if data["schema_version"] not in {
        "substrate-qm-bohr-partition-v1", "substrate-qm-bohr-partition-v2",
    }:
        raise ValueError("unsupported Bohr partition schema")
    if data["gaussian_route"] != protocol.GAUSSIAN_ROUTE:
        raise ValueError("Gaussian route differs from the frozen campaign")
    if data["orca_route"] != protocol.ORCA_ROUTE:
        raise ValueError("ORCA route differs from the frozen campaign")
    if data["substrate_qm_sha256"] != protocol._sha256(Path(protocol.__file__)):
        raise ValueError("substrate QM protocol source differs from the frozen campaign")
    tasks = data["tasks"]
    if len(tasks) != spec["task_count"] or len({item["name"] for item in tasks}) != len(tasks):
        raise ValueError("Bohr partition task count or identities differ")
    results.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": "substrate-qm-bohr-summary-v1",
        "partition_file": partition.name, "task_count": len(tasks),
        "completed": 0, "gaussian_accepted": 0, "gaussian_rejected": 0,
        "orca_accepted": 0, "orca_rejected": 0, "errors": 0,
    }
    summary_path = results / "summary.json"
    for number, task in enumerate(tasks, 1):
        print(f"[substrate-qm] start {number}/{len(tasks)} {task['name']}", flush=True)
        try:
            if "gaussian_reuse" in task:
                status = run_reused_gaussian_task(task, results)
            else:
                status = run_task(task, results)
        except Exception as exc:
            summary["errors"] += 1
            print(f"[substrate-qm] error {task['name']}: {exc}", flush=True)
        else:
            summary["completed"] += 1
            summary[f"gaussian_{status['gaussian']}"] += 1
            if status["orca"] in {"accepted", "rejected"}:
                summary[f"orca_{status['orca']}"] += 1
        summary["updated_at"] = datetime.now().astimezone().isoformat()
        _record(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(run_partition(args.spec, args.results), indent=2))


if __name__ == "__main__":
    main()
