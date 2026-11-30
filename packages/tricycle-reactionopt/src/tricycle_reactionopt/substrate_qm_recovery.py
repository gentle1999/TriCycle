"""Auditable recovery of failed substrate-QM cases under an approved protocol.

Recovery never edits the original campaign. Each PBS element owns one failed
substrate and writes its attempts to a separate run directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from .conformers import sample_conformer_ensemble
from .models import ConformerSamplingConfig
from .substrate_qm import (
    ORCA_MPI_ENV,
    _atomic_json,
    _coordinates,
    _last_orientation,
    _run,
    _verify,
    gaussian_input,
    orca_input,
    validate_gaussian,
    validate_orca,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(recovery_dir: Path, source_dir: Path, audit_path: Path) -> None:
    """Freeze the source failure ledger and create a single-node PBS launcher."""

    if (recovery_dir / "request.json").exists():
        raise ValueError("recovery directory is already prepared")
    _verify(source_dir)
    audit = json.loads(audit_path.read_text())
    if audit["campaign"] != str(source_dir):
        raise ValueError("failure audit belongs to a different campaign")
    cases = audit["failures"]
    if len(cases) != len({case["index"] for case in cases}):
        raise ValueError("duplicate substrate indices in failure audit")
    for case in cases:
        status_path = Path(case["status_path"])
        if _sha256(status_path) != case["status_sha256"]:
            raise ValueError(f"source status changed: {status_path}")
        if case["category"] not in {
            "embedding_failure", "all_imaginary_frequency", "gaussian_optimization_failure"
        }:
            raise ValueError(f"unsupported recovery category: {case['category']}")
    recovery_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(recovery_dir / "request.json", {
        "schema_version": "substrate-qm-recovery-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "source_dir": str(source_dir),
        "audit_path": str(audit_path),
        "audit_sha256": _sha256(audit_path),
        "recovery_source_sha256": _sha256(Path(__file__)),
        "cases": cases,
        "smoke_indices": {
            "embedding_failure": 936,
            "all_imaginary_frequency": 140,
            "gaussian_optimization_failure": 750,
        },
        "embedding_seeds": list(range(3408, 3418)),
        "imaginary_mode_max_displacement_angstrom": 0.1,
        "acceptance": "Gaussian normal termination, Opt complete, all frequencies > 0; ORCA normal termination and final energy",
    })
    pbs = f'''#!/bin/bash
#PBS -N substrate_qm_rescue
#PBS -l nodes=1:ppn=16
#PBS -l walltime=168:00:00
#PBS -j oe
#PBS -q pool
source "$HOME/g16-c01avx2-env.sh"
module load orca/6.1.1
set -eo pipefail
export PYTHONPATH="{recovery_dir}/source/tricycle-core/src:{recovery_dir}/source/tricycle-reactionopt/src:{recovery_dir}/source/tricycle-rits/src"
export CASE="${{CASE:-${{PBS_ARRAYID:-}}}}"
python3 -m tricycle_reactionopt.substrate_qm_recovery worker "{recovery_dir}" "$CASE"
'''
    (recovery_dir / "worker.pbs").write_text(pbs)
    gate = f'''#!/bin/bash
#PBS -N substrate_qm_gate
#PBS -l nodes=1:ppn=1
#PBS -l walltime=00:10:00
#PBS -j oe
#PBS -q pool
set -eo pipefail
export PYTHONPATH="{recovery_dir}/source/tricycle-core/src:{recovery_dir}/source/tricycle-reactionopt/src:{recovery_dir}/source/tricycle-rits/src"
python3 -m tricycle_reactionopt.substrate_qm_recovery submit-batch "{recovery_dir}"
'''
    (recovery_dir / "batch-gate.pbs").write_text(gate)


def _request(recovery_dir: Path) -> dict[str, Any]:
    request = json.loads((recovery_dir / "request.json").read_text())
    if _sha256(Path(__file__)) != request["recovery_source_sha256"]:
        raise ValueError("recovery worker differs from prepared source")
    if _sha256(Path(request["audit_path"])) != request["audit_sha256"]:
        raise ValueError("source failure audit changed")
    _verify(Path(request["source_dir"]))
    return request


def _mode_geometry(log: str, atom_count: int, max_displacement: float) -> list[list[tuple[str, float, float, float]]]:
    """Return both downhill guesses from the first imaginary Gaussian mode."""

    geometry = _last_orientation(log, atom_count)
    lines = log.splitlines()
    for index, line in enumerate(lines):
        if "Frequencies --" not in line:
            continue
        frequencies = [float(value) for value in line.split("--", 1)[1].split()]
        negative = next((i for i, value in enumerate(frequencies) if value < 0), None)
        if negative is None:
            continue
        header = next((j for j in range(index + 1, min(index + 9, len(lines)))
                       if re.match(r"\s*Atom\s+AN\s+X\s+Y\s+Z", lines[j])), None)
        if header is None:
            raise ValueError("Gaussian normal-mode coordinate table is missing")
        vectors = []
        for row in lines[header + 1:header + 1 + atom_count]:
            fields = row.split()
            offset = 2 + 3 * negative
            if len(fields) < offset + 3 or not fields[0].isdigit():
                raise ValueError("Gaussian normal-mode coordinate table is incomplete")
            vectors.append(tuple(float(v) for v in fields[offset:offset + 3]))
        if len(vectors) != atom_count:
            raise ValueError("Gaussian normal-mode atom count differs from geometry")
        array = np.asarray(vectors, dtype=float)
        norm = float(np.max(np.linalg.norm(array, axis=1)))
        if norm <= 0 or not np.isfinite(norm):
            raise ValueError("Gaussian imaginary mode has no usable displacement")
        displacement = array * (max_displacement / norm)
        return [
            [(element, x + sign * dx, y + sign * dy, z + sign * dz)
             for (element, x, y, z), (dx, dy, dz) in zip(geometry, displacement, strict=True)]
            for sign in (1, -1)
        ]
    raise ValueError("Gaussian log contains no imaginary normal mode")


def _same_geometry(left: list[tuple[str, float, float, float]],
                   right: list[tuple[str, float, float, float]]) -> bool:
    if len(left) != len(right) or [a[0] for a in left] != [a[0] for a in right]:
        return False
    x = np.asarray([a[1:] for a in left], dtype=float)
    y = np.asarray([a[1:] for a in right], dtype=float)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    u, _singular, vt = np.linalg.svd(x.T @ y)
    rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    rms = float(np.sqrt(np.mean(np.sum((x @ rotation - y) ** 2, axis=1))))
    return rms < 0.05


def _source_guesses(case: dict[str, Any], request: dict[str, Any]) -> list[tuple[str, list[tuple[str, float, float, float]]]]:
    status_path = Path(case["status_path"])
    status = json.loads(status_path.read_text())
    if _sha256(status_path) != case["status_sha256"]:
        raise ValueError("source status changed after recovery preparation")
    conformers = status["conformers"]
    if case["category"] == "gaussian_optimization_failure":
        name = conformers[-1]["name"]
        log = (status_path.parent / f"{name}.log").read_text(errors="replace")
        return [("restart", _last_orientation(log, Chem.AddHs(Chem.MolFromSmiles(status["smiles"])).GetNumAtoms()))]
    atom_count = Chem.AddHs(Chem.MolFromSmiles(status["smiles"])).GetNumAtoms()
    unique: list[tuple[str, list[tuple[str, float, float, float]]]] = []
    for conformer in conformers:
        name = conformer["name"]
        log = (status_path.parent / f"{name}.log").read_text(errors="replace")
        geometry = _last_orientation(log, atom_count)
        if any(_same_geometry(geometry, previous) for _, previous in unique):
            continue
        unique.append((name, geometry))
    guesses = []
    for name, _geometry in unique:
        log = (status_path.parent / f"{name}.log").read_text(errors="replace")
        for direction, geometry in zip(("plus", "minus"), _mode_geometry(
            log, atom_count, request["imaginary_mode_max_displacement_angstrom"]
        ), strict=True):
            guesses.append((f"{name}-{direction}", geometry))
    return guesses


def _calculate(name: str, geometry: list[tuple[str, float, float, float]],
               charge: int, mult: int, scratch: Path, destination: Path,
               environment: dict[str, str]) -> dict[str, Any]:
    record: dict[str, Any] = {"name": name, "gaussian": "pending", "orca": "not_started"}
    gjf = scratch / f"{name}.gjf"
    gjf.write_text(gaussian_input(name, charge, mult, geometry))
    shutil.copy2(gjf, destination / gjf.name)
    glog = scratch / f"{name}.log"
    with gjf.open() as input_stream, glog.open("w") as output_stream:
        code = subprocess.run(["g16"], cwd=scratch, stdin=input_stream, stdout=output_stream,
                              stderr=subprocess.STDOUT, env=environment, check=False).returncode
    shutil.copy2(glog, destination / glog.name)
    record["gaussian_exit_code"] = code
    try:
        if code:
            raise ValueError(f"Gaussian exit code {code}")
        frequencies, optimized = validate_gaussian(glog.read_text(errors="replace"), len(geometry))
        record["gaussian"] = "accepted"
        record["minimum_frequency_cm-1"] = min(frequencies)
    except ValueError as exc:
        record["gaussian"] = "rejected"
        record["reason"] = str(exc)
        return record
    inp = scratch / f"{name}.inp"
    inp.write_text(orca_input(charge, mult, optimized))
    shutil.copy2(inp, destination / inp.name)
    output = scratch / f"{name}.orcaout"
    code = _run(["orca", inp.name], scratch, output, {**environment, **ORCA_MPI_ENV})
    shutil.copy2(output, destination / output.name)
    record["orca_exit_code"] = code
    try:
        if code:
            raise ValueError(f"ORCA exit code {code}")
        record["orca_energy_hartree"] = validate_orca(output.read_text(errors="replace"))
        record["orca"] = "accepted"
    except ValueError as exc:
        record["orca"] = "rejected"
        record["reason"] = str(exc)
    return record


def worker(recovery_dir: Path, case_number: int) -> None:
    request = _request(recovery_dir)
    if case_number < 0 or case_number >= len(request["cases"]):
        raise ValueError("recovery case number out of range")
    nodefile = os.environ.get("PBS_NODEFILE")
    if nodefile and len(set(Path(nodefile).read_text().split())) != 1:
        raise ValueError("recovery requires all 16 cores on one node")
    case = request["cases"][case_number]
    destination = recovery_dir / "results" / case["identity"]
    destination.mkdir(parents=True, exist_ok=True)
    status_path = destination / "status.json"
    if status_path.exists() and json.loads(status_path.read_text()).get("complete"):
        return
    status: dict[str, Any] = {
        "case_number": case_number, "source_index": case["index"],
        "identity": case["identity"], "category": case["category"],
        "attempts": [], "complete": False, "success": False,
    }
    try:
        mol = Chem.AddHs(Chem.MolFromSmiles(case["smiles"]))
        charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
        radicals = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
        if radicals > 1:
            raise ValueError("multiple radical electrons require explicit spin assignment")
        environment = dict(os.environ)
        with tempfile.TemporaryDirectory(prefix=f"substrate-qm-rescue-{case['index']}-", dir="/tmp") as temporary:
            scratch = Path(temporary)
            environment["GAUSS_SCRDIR"] = str(scratch)
            if case["category"] == "embedding_failure":
                for seed in request["embedding_seeds"]:
                    try:
                        sampled = sample_conformer_ensemble(
                            mol, replace(ConformerSamplingConfig(), random_seed=seed),
                            side=case["role"],
                        )
                    except Exception as exc:
                        status["attempts"].append({"seed": seed, "sampling_error": f"{type(exc).__name__}: {exc}"})
                        _atomic_json(status_path, status)
                        continue
                    for number, conformer in enumerate(sampled.GetConformers()):
                        name = f"{case['identity']}-seed{seed}-c{number:02d}"
                        record = _calculate(name, _coordinates(sampled, conformer), charge,
                                            radicals + 1, scratch, destination, environment)
                        record["seed"] = seed
                        status["attempts"].append(record)
                        status["success"] |= record["orca"] == "accepted"
                        _atomic_json(status_path, status)
                    if status["success"]:
                        break
            else:
                for name, geometry in _source_guesses(case, request):
                    record = _calculate(name, geometry, charge, radicals + 1, scratch,
                                        destination, environment)
                    status["attempts"].append(record)
                    status["success"] |= record["orca"] == "accepted"
                    _atomic_json(status_path, status)
        status["complete"] = True
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _atomic_json(status_path, status)


def submit_batch(recovery_dir: Path) -> dict[str, Any]:
    """Submit only categories whose representative smoke produced usable data."""

    request = _request(recovery_dir)
    receipt_path = recovery_dir / "batch-submission.json"
    if receipt_path.exists():
        raise ValueError("recovery batch submission already recorded")
    cases = request["cases"]
    by_index = {case["index"]: case for case in cases}
    categories: dict[str, dict[str, Any]] = {}
    for category, index in request["smoke_indices"].items():
        case = by_index[index]
        status_path = recovery_dir / "results" / case["identity"] / "status.json"
        if not status_path.exists():
            categories[category] = {"smoke_index": index, "outcome": "missing"}
            continue
        status = json.loads(status_path.read_text())
        if not status.get("complete"):
            categories[category] = {"smoke_index": index, "outcome": "incomplete"}
        elif not status.get("success"):
            categories[category] = {"smoke_index": index, "outcome": "failed"}
        else:
            numbers = [number for number, item in enumerate(cases)
                       if item["category"] == category]
            categories[category] = {
                "smoke_index": index, "outcome": "passed", "case_numbers": numbers,
            }
    if any(item["outcome"] in {"missing", "incomplete"} for item in categories.values()):
        raise ValueError("not all recovery smoke jobs have finished")
    receipt: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(), "categories": categories,
        "submissions": [],
    }
    for category, item in categories.items():
        if item["outcome"] != "passed":
            continue
        command = ["qsub", "-t", ",".join(map(str, item["case_numbers"])),
                   str(recovery_dir / "worker.pbs")]
        job = subprocess.run(command, cwd=recovery_dir, capture_output=True,
                             text=True, check=True)
        receipt["submissions"].append({
            "category": category, "command": command, "job_id": job.stdout.strip(),
        })
        _atomic_json(receipt_path, receipt)
    if not receipt["submissions"]:
        _atomic_json(receipt_path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("recovery_dir", type=Path)
    prep.add_argument("source_dir", type=Path)
    prep.add_argument("audit_path", type=Path)
    run = sub.add_parser("worker")
    run.add_argument("recovery_dir", type=Path)
    run.add_argument("case_number", type=int)
    submit_parser = sub.add_parser("submit-batch")
    submit_parser.add_argument("recovery_dir", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.recovery_dir, args.source_dir, args.audit_path)
    elif args.command == "worker":
        worker(args.recovery_dir, args.case_number)
    else:
        print(json.dumps(submit_batch(args.recovery_dir), indent=2))


if __name__ == "__main__":
    main()
