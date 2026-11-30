"""PBS substrate conformer optimization and validated ORCA single points.

This module uses ReactionOpt's existing conformer sampler. A PBS array element
owns one substrate and records every conformer outcome independently.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from rdkit import Chem

from .conformers import sample_conformer_ensemble
from .models import ConformerSamplingConfig

GAUSSIAN_ROUTE = "#p b3lyp/def2svp opt freq em=gd3bj"
ORCA_ROUTE = "! wB97M-V def2-TZVPP RIJCOSX def2/J TightSCF DefGrid3 NoAutoStart SP"
QUEUE = "pool"
ORCA_MPI_ENV = {"OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,vader"}
FREQUENCY_RE = re.compile(r"^\s*Frequencies\s*--\s*(.*)$", re.MULTILINE)
ORIENTATION_RE = re.compile(r"^\s*(?:Standard|Input) orientation:\s*$", re.MULTILINE)
ORCA_ENERGY_RE = re.compile(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _rows(run_dir: Path) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for role in ("ene", "diene"):
        with (run_dir / f"selected-{role}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["role"] != role or not row["isomeric_smiles"]:
                    raise ValueError(f"invalid {role} row {len(result)}")
                result.append(row)
    return result


def _identity(index: int, row: dict[str, str]) -> str:
    source_id = row["zinc_id"] or f"fixed-{row['fixed_substrate_id']}"
    return f"{index:05d}-{row['role']}-{source_id}"


def _charge_mult(mol: Any) -> tuple[int, int]:
    charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    radicals = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    if radicals > 1:
        raise ValueError("multiple radical electrons require an explicit spin assignment")
    return charge, radicals + 1


def _coordinates(mol: Any, conformer: Any) -> list[tuple[str, float, float, float]]:
    return [
        (atom.GetSymbol(), *map(float, conformer.GetAtomPosition(atom.GetIdx())))
        for atom in mol.GetAtoms()
    ]


def gaussian_input(name: str, charge: int, mult: int,
                   coordinates: list[tuple[str, float, float, float]]) -> str:
    lines = [f"%chk={name}.chk", "%nprocshared=16", "%mem=32GB",
             GAUSSIAN_ROUTE, "", name, "", f"{charge} {mult}"]
    lines.extend(f"{element:<2} {x: .10f} {y: .10f} {z: .10f}"
                 for element, x, y, z in coordinates)
    return "\n".join(lines) + "\n\n"


def orca_input(charge: int, mult: int,
               coordinates: list[tuple[str, float, float, float]]) -> str:
    lines = [ORCA_ROUTE, "", "%pal", "  nprocs 16", "end", "",
             "%maxcore 4000", "", "%scf", "  MaxIter 300", "end", "",
             f"* xyz {charge} {mult}"]
    lines.extend(f"{element:<2} {x: .10f} {y: .10f} {z: .10f}"
                 for element, x, y, z in coordinates)
    return "\n".join([*lines, "*", ""])


def _last_orientation(log: str, atom_count: int) -> list[tuple[str, float, float, float]]:
    matches = list(ORIENTATION_RE.finditer(log))
    periodic = Chem.GetPeriodicTable()
    for match in reversed(matches):
        lines = log[match.end():].lstrip("\r\n").splitlines()
        if len(lines) < 5:
            continue
        coordinates: list[tuple[str, float, float, float]] = []
        for line in lines[4:]:
            fields = line.split()
            if len(fields) < 6 or not fields[0].isdigit():
                break
            try:
                coordinates.append((periodic.GetElementSymbol(int(fields[1])),
                                    float(fields[3]), float(fields[4]), float(fields[5])))
            except (ValueError, RuntimeError):
                break
        if len(coordinates) == atom_count:
            return coordinates
    raise ValueError("final Gaussian orientation missing or has the wrong atom count")


def validate_gaussian(log: str, atom_count: int) -> tuple[list[float], list[tuple[str, float, float, float]]]:
    if not re.search(r"Normal termination of Gaussian 16", log):
        raise ValueError("Gaussian did not terminate normally")
    if "Optimization completed." not in log:
        raise ValueError("Gaussian optimization did not complete")
    if "Harmonic frequencies" not in log:
        raise ValueError("Gaussian frequency analysis is missing")
    values = [float(value) for match in FREQUENCY_RE.finditer(log)
              for value in match.group(1).split()]
    if not values:
        raise ValueError("no vibrational frequencies were parsed")
    if len(values) not in {3 * atom_count - 6, 3 * atom_count - 5}:
        raise ValueError("incomplete or unexpected number of vibrational frequencies")
    if any(value <= 0 for value in values):
        raise ValueError("imaginary or zero vibrational frequency")
    return values, _last_orientation(log, atom_count)


def validate_orca(output: str) -> float:
    if "ORCA TERMINATED NORMALLY" not in output:
        raise ValueError("ORCA did not terminate normally")
    energies = ORCA_ENERGY_RE.findall(output)
    if not energies:
        raise ValueError("ORCA final single-point energy missing")
    return float(energies[-1])


def prepare(run_dir: Path, ene_csv: Path, diene_csv: Path) -> None:
    if (run_dir / "request.json").exists():
        raise ValueError("run directory is already prepared")
    run_dir.mkdir(parents=True, exist_ok=True)
    for role, source in (("ene", ene_csv), ("diene", diene_csv)):
        destination = run_dir / f"selected-{role}.csv"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
    rows = _rows(run_dir)
    ene_count = sum(row["role"] == "ene" for row in rows)
    diene_count = len(rows) - ene_count
    if not ene_count or not diene_count:
        raise ValueError("frozen substrate space must contain both ene and diene rows")
    _atomic_json(run_dir / "request.json", {
        "schema_version": "substrate-qm-v1", "created_at": datetime.now().astimezone().isoformat(),
        "substrate_count": len(rows), "sampling": ConformerSamplingConfig().to_dict(),
        "gaussian_route": GAUSSIAN_ROUTE, "orca_route": ORCA_ROUTE,
        "gaussian_cores": 16, "gaussian_memory_gb": 32,
        "orca_cores": 16, "orca_maxcore_mb": 4000,
        "queue": QUEUE, "array_slot_limit": None,
        "orca_mpi_env": ORCA_MPI_ENV,
        "ene_sha256": _sha256(run_dir / "selected-ene.csv"),
        "diene_sha256": _sha256(run_dir / "selected-diene.csv"),
        "source_sha256": _sha256(Path(__file__)),
        "sampler_sha256": _sha256(Path(__file__).with_name("conformers.py")),
        "models_sha256": _sha256(Path(__file__).with_name("models.py")),
        "smoke_indices": [0, ene_count],
        "acceptance": "Gaussian normal termination, Opt completed, all parsed vibrational frequencies > 0; ORCA normal termination and final energy",
    })
    pbs = f'''#!/bin/bash
#PBS -N substrate_qm
#PBS -l nodes=1:ppn=16
#PBS -l walltime=168:00:00
#PBS -j oe
#PBS -q {QUEUE}
source "$HOME/g16-c01avx2-env.sh"
module load orca/6.1.1
set -eo pipefail
export PYTHONPATH="{run_dir}/source/tricycle-core/src:{run_dir}/source/tricycle-reactionopt/src:{run_dir}/source/tricycle-rits/src"
export INDEX="${{INDEX:-${{PBS_ARRAYID:-}}}}"
python3 -m tricycle_reactionopt.substrate_qm worker "{run_dir}" "$INDEX"
'''
    (run_dir / "worker.pbs").write_text(pbs)


def _verify(run_dir: Path) -> dict[str, Any]:
    request = json.loads((run_dir / "request.json").read_text())
    for role in ("ene", "diene"):
        if _sha256(run_dir / f"selected-{role}.csv") != request[f"{role}_sha256"]:
            raise ValueError(f"selected-{role}.csv has changed")
    if _sha256(Path(__file__)) != request["source_sha256"]:
        raise ValueError("worker source differs from prepared source")
    if _sha256(Path(__file__).with_name("conformers.py")) != request["sampler_sha256"]:
        raise ValueError("ReactionOpt sampler differs from prepared source")
    if _sha256(Path(__file__).with_name("models.py")) != request["models_sha256"]:
        raise ValueError("ReactionOpt model differs from prepared source")
    return request


def _run(command: list[str], cwd: Path, output: Path, env: dict[str, str]) -> int:
    with output.open("w") as stream:
        return subprocess.run(command, cwd=cwd, stdout=stream,
                              stderr=subprocess.STDOUT, env=env, check=False).returncode


def worker(run_dir: Path, index: int) -> None:
    _verify(run_dir)
    nodefile = os.environ.get("PBS_NODEFILE")
    if nodefile and len(set(Path(nodefile).read_text().split())) != 1:
        raise ValueError("this workflow requires all 16 cores on one node")
    rows = _rows(run_dir)
    if index < 0 or index >= len(rows):
        raise ValueError("substrate index outside frozen space")
    row = rows[index]
    identity = _identity(index, row)
    destination = run_dir / "results" / identity
    destination.mkdir(parents=True, exist_ok=True)
    summary_path = destination / "status.json"
    if summary_path.exists() and json.loads(summary_path.read_text()).get("complete"):
        return
    summary: dict[str, Any] = {"index": index, "identity": identity,
        "role": row["role"], "smiles": row["isomeric_smiles"], "conformers": [],
        "complete": False}
    try:
        mol = Chem.MolFromSmiles(row["isomeric_smiles"])
        if mol is None:
            raise ValueError("RDKit could not parse substrate SMILES")
        mol = Chem.AddHs(mol)
        charge, mult = _charge_mult(mol)
        sampled = sample_conformer_ensemble(mol, ConformerSamplingConfig(), side=row["role"])
        if sampled.GetNumConformers() == 0:
            raise ValueError("ReactionOpt returned no conformers")
        gaussian = shutil.which("g16")
        orca = shutil.which("orca")
        if not gaussian or not orca:
            raise RuntimeError("g16 and orca must both be on PATH")
        with tempfile.TemporaryDirectory(prefix=f"substrate-qm-{index}-", dir="/tmp") as temp:
            scratch = Path(temp)
            environment = dict(os.environ)
            environment["GAUSS_SCRDIR"] = str(scratch)
            for conformer_index, conformer in enumerate(sampled.GetConformers()):
                name = f"{identity}-c{conformer_index:02d}"
                record: dict[str, Any] = {"name": name, "gaussian": "pending", "orca": "not_started"}
                summary["conformers"].append(record)
                _atomic_json(summary_path, summary)
                xyz = _coordinates(sampled, conformer)
                gjf = scratch / f"{name}.gjf"
                gjf.write_text(gaussian_input(name, charge, mult, xyz))
                shutil.copy2(gjf, destination / gjf.name)
                glog = scratch / f"{name}.log"
                # Gaussian reads the input stream rather than a filename in this installation.
                with gjf.open("r") as input_stream, glog.open("w") as output_stream:
                    returncode = subprocess.run([gaussian], cwd=scratch, stdin=input_stream,
                        stdout=output_stream, stderr=subprocess.STDOUT,
                        env=environment, check=False).returncode
                shutil.copy2(glog, destination / glog.name)
                record["gaussian_exit_code"] = returncode
                try:
                    if returncode:
                        raise ValueError(f"Gaussian exit code {returncode}")
                    frequencies, optimized = validate_gaussian(glog.read_text(errors="replace"), sampled.GetNumAtoms())
                    record["gaussian"] = "accepted"
                    record["minimum_frequency_cm-1"] = min(frequencies)
                except ValueError as exc:
                    record["gaussian"] = "rejected"
                    record["reason"] = str(exc)
                    _atomic_json(summary_path, summary)
                    continue
                inp = scratch / f"{name}.inp"
                inp.write_text(orca_input(charge, mult, optimized))
                shutil.copy2(inp, destination / inp.name)
                oout = scratch / f"{name}.orcaout"
                orca_environment = {**environment, **ORCA_MPI_ENV}
                returncode = _run([orca, inp.name], scratch, oout, orca_environment)
                shutil.copy2(oout, destination / oout.name)
                record["orca_exit_code"] = returncode
                try:
                    if returncode:
                        raise ValueError(f"ORCA exit code {returncode}")
                    record["orca_energy_hartree"] = validate_orca(oout.read_text(errors="replace"))
                    record["orca"] = "accepted"
                except ValueError as exc:
                    record["orca"] = "rejected"
                    record["reason"] = str(exc)
                _atomic_json(summary_path, summary)
        summary["complete"] = True
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _atomic_json(summary_path, summary)


def submit(run_dir: Path, batch: bool) -> list[str]:
    request = _verify(run_dir)
    smoke_indices = request["smoke_indices"]
    receipt_path = run_dir / ("batch-submission.json" if batch else "smoke-submission.json")
    if receipt_path.exists():
        raise ValueError(f"submission already recorded in {receipt_path}")
    if batch:
        for index in smoke_indices:
            row = _rows(run_dir)[index]
            status_path = run_dir / "results" / _identity(index, row) / "status.json"
            if not status_path.exists():
                raise ValueError(f"smoke index {index} has no result")
            status = json.loads(status_path.read_text())
            if not status.get("complete") or not any(
                conf.get("orca") == "accepted" for conf in status["conformers"]
            ):
                raise ValueError(f"smoke index {index} did not pass end-to-end validation")
            if any(conf.get("gaussian") == "rejected" and conf.get("orca") != "not_started"
                   for conf in status["conformers"]):
                raise ValueError(f"smoke index {index} violated the frequency gate")
        commands = [["qsub", "-t", f"0-{request['substrate_count'] - 1}",
                     str(run_dir / "worker.pbs")]]
    else:
        commands = [["qsub", "-v", f"INDEX={index}", str(run_dir / "worker.pbs")]
                    for index in smoke_indices]
    receipts = []
    for command in commands:
        job = subprocess.run(command, cwd=run_dir, capture_output=True, text=True, check=True)
        receipts.append(job.stdout.strip())
        _atomic_json(receipt_path, {"job_ids": receipts, "commands": commands,
                                    "submitted_at": datetime.now().astimezone().isoformat()})
    return receipts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("run_dir", type=Path)
    prep.add_argument("ene_csv", type=Path)
    prep.add_argument("diene_csv", type=Path)
    run = sub.add_parser("worker")
    run.add_argument("run_dir", type=Path)
    run.add_argument("index", type=int)
    submit_parser = sub.add_parser("submit")
    submit_parser.add_argument("run_dir", type=Path)
    submit_parser.add_argument("--batch", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run_dir, args.ene_csv, args.diene_csv)
    elif args.command == "worker":
        worker(args.run_dir, args.index)
    else:
        print("\n".join(submit(args.run_dir, args.batch)))


if __name__ == "__main__":
    main()
