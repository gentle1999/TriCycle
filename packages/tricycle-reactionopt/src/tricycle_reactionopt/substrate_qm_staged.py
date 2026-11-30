"""Split a frozen substrate campaign into sampling, Gaussian, and ORCA jobs.

One sampling job produces the existing ReactionOpt ensemble for one substrate.
Each subsequent array element owns exactly one conformer's Gaussian or ORCA run.
The original campaign remains an immutable source of inputs and run evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from rdkit import Chem

from .conformers import sample_conformer_ensemble
from .models import ConformerSamplingConfig
from .substrate_qm import (
    ORCA_MPI_ENV,
    _atomic_json,
    _charge_mult,
    _coordinates,
    _identity,
    _rows,
    _sha256,
    gaussian_input,
    orca_input,
    validate_gaussian,
    validate_orca,
)
from .substrate_qm import _verify as _verify_original

TASKS_PER_ARRAY = 2000


def _pythonpath(run_dir: Path) -> str:
    return ":".join(str(run_dir / "source" / package / "src") for package in (
        "tricycle-core", "tricycle-reactionopt", "tricycle-rits"
    ))


def _pbs(run_dir: Path, stage: str, cores: int, walltime: str, command: str) -> str:
    setup = (
        'source "$HOME/g16-c01avx2-env.sh"\n' if stage == "gaussian" else
        "module load orca/6.1.1\n" if stage == "orca" else ""
    )
    return (
        "#!/bin/bash\n"
        f"#PBS -N substrate_{stage}\n"
        f"#PBS -l nodes=1:ppn={cores}\n"
        f"#PBS -l walltime={walltime}\n"
        "#PBS -j oe\n#PBS -q pool\n"
        f"{setup}"
        "set -eo pipefail\n"
        f"export PYTHONPATH={shlex.quote(_pythonpath(run_dir))}\n"
        f"{command}\n"
    )


def _remote_gate(run_dir: Path, command: str) -> str:
    remote = shlex.join([
        "env", f"PYTHONPATH={_pythonpath(run_dir)}", "python3", "-m",
        "tricycle_reactionopt.substrate_qm_staged", command, str(run_dir),
    ])
    result = "ssh -o BatchMode=yes -o StrictHostKeyChecking=no tc6000 " + shlex.quote(remote)
    if command == "advance-orca":
        result += ' "$CHUNK"'
    return result


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def prepare(run_dir: Path, original_dir: Path, indices: list[int]) -> None:
    """Bind a new run to selected substrate indices from a frozen campaign."""
    if (run_dir / "request.json").exists():
        raise ValueError("staged run is already prepared")
    original = _verify_original(original_dir)
    rows = _rows(original_dir)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("indices must be nonempty and unique")
    if any(index < 0 or index >= len(rows) for index in indices):
        raise ValueError("substrate index outside frozen space")
    if original["sampling"] != ConformerSamplingConfig().to_dict():
        raise ValueError("original sampling configuration differs from staged worker")
    run_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(run_dir / "request.json", {
        "schema_version": "substrate-qm-staged-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "original_dir": str(original_dir.resolve()),
        "original_request_sha256": _sha256(original_dir / "request.json"),
        "source_sha256": _sha256(Path(__file__)),
        "indices": sorted(indices),
        "sampling": original["sampling"],
        "gaussian_route": original["gaussian_route"],
        "orca_route": original["orca_route"],
        "acceptance": original["acceptance"],
        "queue": "pool", "array_slot_limit": None,
    })
    (run_dir / "sample.pbs").write_text(_pbs(
        run_dir, "sample", 1, "04:00:00",
        f'python3 -m tricycle_reactionopt.substrate_qm_staged sample "{run_dir}" "$PBS_ARRAYID"',
    ))
    (run_dir / "gaussian.pbs").write_text(_pbs(
        run_dir, "gaussian", 16, "168:00:00",
        f'python3 -m tricycle_reactionopt.substrate_qm_staged gaussian "{run_dir}" "$CHUNK" "$PBS_ARRAYID"',
    ))
    (run_dir / "orca.pbs").write_text(_pbs(
        run_dir, "orca", 16, "168:00:00",
        f'python3 -m tricycle_reactionopt.substrate_qm_staged orca "{run_dir}" "$CHUNK" "$PBS_ARRAYID"',
    ))
    (run_dir / "gaussian-gate.pbs").write_text(_pbs(
        run_dir, "gaussian_gate", 1, "01:00:00", _remote_gate(run_dir, "advance-gaussian"),
    ))
    (run_dir / "orca-gate.pbs").write_text(_pbs(
        run_dir, "orca_gate", 1, "01:00:00", _remote_gate(run_dir, "advance-orca"),
    ))


def _request(run_dir: Path) -> dict[str, Any]:
    request = json.loads((run_dir / "request.json").read_text())
    original_dir = Path(request["original_dir"])
    if _sha256(Path(__file__)) != request["source_sha256"]:
        raise ValueError("staged worker source differs from prepared source")
    if _sha256(original_dir / "request.json") != request["original_request_sha256"]:
        raise ValueError("original request changed")
    original = _verify_original(original_dir)
    for key in ("sampling", "gaussian_route", "orca_route", "acceptance"):
        if request[key] != original[key]:
            raise ValueError(f"original {key} differs from staged request")
    return request


def _single_node() -> None:
    nodefile = os.environ.get("PBS_NODEFILE")
    if nodefile and len(set(Path(nodefile).read_text().split())) != 1:
        raise ValueError("all assigned cores must be on one node")


def _destination(run_dir: Path, request: dict[str, Any], index: int) -> Path:
    row = _rows(Path(request["original_dir"]))[index]
    return run_dir / "results" / _identity(index, row)


def sample(run_dir: Path, array_index: int) -> None:
    request = _request(run_dir)
    _single_node()
    index = request["indices"][array_index]
    row = _rows(Path(request["original_dir"]))[index]
    destination = _destination(run_dir, request, index)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "sampling.json"
    if path.exists() and json.loads(path.read_text()).get("complete"):
        return
    result: dict[str, Any] = {"index": index, "identity": _identity(index, row),
                              "complete": False, "conformers": []}
    try:
        mol = Chem.MolFromSmiles(row["isomeric_smiles"])
        if mol is None:
            raise ValueError("RDKit could not parse substrate SMILES")
        mol = Chem.AddHs(mol)
        charge, multiplicity = _charge_mult(mol)
        sampled = sample_conformer_ensemble(
            mol, ConformerSamplingConfig.from_mapping(request["sampling"]), side=row["role"]
        )
        if sampled.GetNumConformers() == 0:
            raise ValueError("ReactionOpt returned no conformers")
        result["charge"] = charge
        result["multiplicity"] = multiplicity
        result["conformers"] = [
            {"name": f"{result['identity']}-c{number:02d}",
             "coordinates": _coordinates(sampled, conformer)}
            for number, conformer in enumerate(sampled.GetConformers())
        ]
        result["complete"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _atomic_json(path, result)


def _task(run_dir: Path, stage: str, chunk: int, array_index: int) -> dict[str, int]:
    mapping = json.loads((run_dir / "tasks" / f"{stage}-{chunk:03d}.json").read_text())
    return mapping[array_index]


def gaussian(run_dir: Path, chunk: int, array_index: int) -> None:
    request = _request(run_dir)
    _single_node()
    item = _task(run_dir, "gaussian", chunk, array_index)
    destination = _destination(run_dir, request, item["index"])
    sampling = json.loads((destination / "sampling.json").read_text())
    if not sampling["complete"]:
        raise ValueError("sampling is incomplete")
    conformer = sampling["conformers"][item["conformer"]]
    name = conformer["name"]
    path = destination / f"{name}.gaussian.json"
    if path.exists() and json.loads(path.read_text()).get("complete"):
        return
    result: dict[str, Any] = {"name": name, "index": item["index"],
                              "conformer": item["conformer"], "complete": False}
    try:
        executable = shutil.which("g16")
        if not executable:
            raise RuntimeError("g16 must be on PATH")
        with tempfile.TemporaryDirectory(prefix=f"substrate-g16-{name}-", dir="/tmp") as temp:
            scratch = Path(temp)
            gjf = scratch / f"{name}.gjf"
            gjf.write_text(gaussian_input(
                name, sampling["charge"], sampling["multiplicity"],
                conformer["coordinates"],
            ))
            shutil.copy2(gjf, destination / gjf.name)
            log = scratch / f"{name}.log"
            with gjf.open() as input_stream, log.open("w") as output_stream:
                code = subprocess.run(
                    [executable], cwd=scratch, stdin=input_stream, stdout=output_stream,
                    stderr=subprocess.STDOUT, env={**os.environ, "GAUSS_SCRDIR": str(scratch)},
                    check=False,
                ).returncode
            shutil.copy2(log, destination / log.name)
            result["exit_code"] = code
            result["log_sha256"] = _sha256(destination / log.name)
            try:
                if code:
                    raise ValueError(f"Gaussian exit code {code}")
                frequencies, optimized = validate_gaussian(
                    log.read_text(errors="replace"), len(conformer["coordinates"])
                )
                result["outcome"] = "accepted"
                result["minimum_frequency_cm-1"] = min(frequencies)
                result["optimized_coordinates"] = optimized
            except ValueError as exc:
                result["outcome"] = "rejected"
                result["reason"] = str(exc)
        result["complete"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _atomic_json(path, result)


def orca(run_dir: Path, chunk: int, array_index: int) -> None:
    request = _request(run_dir)
    _single_node()
    item = _task(run_dir, "orca", chunk, array_index)
    destination = _destination(run_dir, request, item["index"])
    sampling = json.loads((destination / "sampling.json").read_text())
    name = sampling["conformers"][item["conformer"]]["name"]
    gaussian_status = json.loads((destination / f"{name}.gaussian.json").read_text())
    if not gaussian_status.get("complete") or gaussian_status.get("outcome") != "accepted":
        raise ValueError("Gaussian frequency gate has not passed")
    if _sha256(destination / f"{name}.log") != gaussian_status["log_sha256"]:
        raise ValueError("accepted Gaussian log changed")
    path = destination / f"{name}.orca.json"
    if path.exists() and json.loads(path.read_text()).get("complete"):
        return
    result: dict[str, Any] = {"name": name, "index": item["index"],
                              "conformer": item["conformer"], "complete": False}
    try:
        executable = shutil.which("orca")
        if not executable:
            raise RuntimeError("orca must be on PATH")
        with tempfile.TemporaryDirectory(prefix=f"substrate-orca-{name}-", dir="/tmp") as temp:
            scratch = Path(temp)
            inp = scratch / f"{name}.inp"
            inp.write_text(orca_input(
                sampling["charge"], sampling["multiplicity"],
                gaussian_status["optimized_coordinates"],
            ))
            shutil.copy2(inp, destination / inp.name)
            output = scratch / f"{name}.orcaout"
            with output.open("w") as stream:
                code = subprocess.run(
                    [executable, inp.name], cwd=scratch, stdout=stream,
                    stderr=subprocess.STDOUT, env={**os.environ, **ORCA_MPI_ENV},
                    check=False,
                ).returncode
            shutil.copy2(output, destination / output.name)
            result["exit_code"] = code
            try:
                if code:
                    raise ValueError(f"ORCA exit code {code}")
                result["energy_hartree"] = validate_orca(output.read_text(errors="replace"))
                result["outcome"] = "accepted"
            except ValueError as exc:
                result["outcome"] = "rejected"
                result["reason"] = str(exc)
        result["complete"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _atomic_json(path, result)


def _submit(command: list[str], run_dir: Path) -> str:
    return subprocess.run(command, cwd=run_dir, capture_output=True, text=True,
                          check=True).stdout.strip()


def submit_samples(run_dir: Path) -> dict[str, Any]:
    request = _request(run_dir)
    path = run_dir / "sample-submission.json"
    if path.exists():
        receipt = json.loads(path.read_text())
    else:
        array = _submit(["qsub", "-t", f"0-{len(request['indices']) - 1}",
                         str(run_dir / "sample.pbs")], run_dir)
        receipt = {"sample_array": array,
                   "submitted_at": datetime.now().astimezone().isoformat()}
        _atomic_json(path, receipt)
    if "gaussian_gate" not in receipt:
        gate = _submit(["qsub", "-W", f"depend=afteranyarray:{receipt['sample_array']}",
                        str(run_dir / "gaussian-gate.pbs")], run_dir)
        receipt["gaussian_gate"] = gate
        _atomic_json(path, receipt)
    return receipt


def advance_gaussian(run_dir: Path, *, submit: bool = True) -> dict[str, Any]:
    request = _request(run_dir)
    receipt_path = run_dir / "gaussian-submission.json"
    tasks: list[dict[str, int]] = []
    missing: list[int] = []
    failed: list[int] = []
    for index in request["indices"]:
        path = _destination(run_dir, request, index) / "sampling.json"
        if not path.exists():
            missing.append(index)
            continue
        status = json.loads(path.read_text())
        if not status.get("complete"):
            failed.append(index)
            continue
        tasks.extend({"index": index, "conformer": number}
                     for number in range(len(status["conformers"])))
    if not submit:
        if receipt_path.exists():
            raise ValueError("bulk Gaussian submission already exists; use a recovery run")
        plan_path = run_dir / "gaussian-plan.json"
        (run_dir / "tasks").mkdir(exist_ok=True)
        chunks = []
        for chunk, start in enumerate(range(0, len(tasks), TASKS_PER_ARRAY)):
            mapping = tasks[start:start + TASKS_PER_ARRAY]
            mapping_path = run_dir / "tasks" / f"gaussian-{chunk:03d}.json"
            if mapping_path.exists():
                if json.loads(mapping_path.read_text()) != mapping:
                    raise ValueError(f"Gaussian task map changed for chunk {chunk}")
            else:
                _write_json(mapping_path, mapping)
            chunks.append({"chunk": chunk, "task_count": len(mapping),
                           "task_map_sha256": _sha256(mapping_path)})
        plan = {"schema_version": "substrate-qm-gaussian-plan-v1",
                "created_at": datetime.now().astimezone().isoformat(),
                "sample_missing": missing, "sample_failed": failed,
                "task_count": len(tasks), "chunks": chunks,
                "submission": "deferred_to_wave_controller"}
        if plan_path.exists():
            previous_plan = json.loads(plan_path.read_text())
            if {key: previous_plan[key] for key in plan if key != "created_at"} != {
                key: plan[key] for key in plan if key != "created_at"
            }:
                raise ValueError("Gaussian plan changed after preparation")
            return previous_plan
        _atomic_json(plan_path, plan)
        return plan
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["task_count"] != len(tasks):
            raise ValueError("sample task count changed after Gaussian submission")
    else:
        receipt = {
            "created_at": datetime.now().astimezone().isoformat(),
            "sample_missing": missing, "sample_failed": failed,
            "task_count": len(tasks), "chunks": [],
        }
    (run_dir / "tasks").mkdir(exist_ok=True)
    for chunk, start in enumerate(range(0, len(tasks), TASKS_PER_ARRAY)):
        mapping = tasks[start:start + TASKS_PER_ARRAY]
        mapping_path = run_dir / "tasks" / f"gaussian-{chunk:03d}.json"
        if mapping_path.exists():
            if json.loads(mapping_path.read_text()) != mapping:
                raise ValueError(f"Gaussian task map changed for chunk {chunk}")
        else:
            _write_json(mapping_path, mapping)
        previous = next((item for item in receipt["chunks"] if item["chunk"] == chunk), None)
        if previous is None:
            array = _submit(["qsub", "-v", f"CHUNK={chunk}", "-t",
                             f"0-{len(mapping) - 1}", str(run_dir / "gaussian.pbs")], run_dir)
            previous = {"chunk": chunk, "task_count": len(mapping), "gaussian_array": array}
            receipt["chunks"].append(previous)
            _atomic_json(receipt_path, receipt)
        if "orca_gate" not in previous:
            gate = _submit(["qsub", "-v", f"CHUNK={chunk}", "-W",
                            f"depend=afteranyarray:{previous['gaussian_array']}",
                            str(run_dir / "orca-gate.pbs")], run_dir)
            previous["orca_gate"] = gate
            _atomic_json(receipt_path, receipt)
    if not tasks:
        _atomic_json(receipt_path, receipt)
    return receipt


def advance_orca(run_dir: Path, chunk: int) -> dict[str, Any]:
    request = _request(run_dir)
    path = run_dir / f"orca-submission-{chunk:03d}.json"
    if path.exists():
        return json.loads(path.read_text())
    gaussian_tasks = json.loads((run_dir / "tasks" / f"gaussian-{chunk:03d}.json").read_text())
    accepted: list[dict[str, int]] = []
    missing: list[dict[str, int]] = []
    rejected: list[dict[str, int]] = []
    for item in gaussian_tasks:
        destination = _destination(run_dir, request, item["index"])
        sampling = json.loads((destination / "sampling.json").read_text())
        name = sampling["conformers"][item["conformer"]]["name"]
        status_path = destination / f"{name}.gaussian.json"
        if not status_path.exists():
            missing.append(item)
            continue
        status = json.loads(status_path.read_text())
        if not status.get("complete"):
            missing.append(item)
        elif status.get("outcome") == "accepted":
            accepted.append(item)
        else:
            rejected.append(item)
    receipt: dict[str, Any] = {
        "chunk": chunk, "created_at": datetime.now().astimezone().isoformat(),
        "accepted_count": len(accepted), "rejected_count": len(rejected),
        "missing": missing,
    }
    if accepted:
        _write_json(run_dir / "tasks" / f"orca-{chunk:03d}.json", accepted)
        receipt["orca_array"] = _submit([
            "qsub", "-v", f"CHUNK={chunk}", "-t", f"0-{len(accepted) - 1}",
            str(run_dir / "orca.pbs"),
        ], run_dir)
    _atomic_json(path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("run_dir", type=Path)
    prep.add_argument("original_dir", type=Path)
    prep.add_argument("indices_json", type=Path)
    for name in ("sample", "gaussian", "orca", "advance-orca"):
        cmd = sub.add_parser(name)
        cmd.add_argument("run_dir", type=Path)
        if name in {"gaussian", "orca", "advance-orca"}:
            cmd.add_argument("chunk", type=int)
        if name in {"sample", "gaussian", "orca"}:
            cmd.add_argument("array_index", type=int)
    for name in ("submit-samples", "advance-gaussian", "plan-gaussian"):
        sub.add_parser(name).add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run_dir, args.original_dir, json.loads(args.indices_json.read_text()))
    elif args.command == "sample":
        sample(args.run_dir, args.array_index)
    elif args.command == "gaussian":
        gaussian(args.run_dir, args.chunk, args.array_index)
    elif args.command == "orca":
        orca(args.run_dir, args.chunk, args.array_index)
    elif args.command == "submit-samples":
        print(json.dumps(submit_samples(args.run_dir), indent=2))
    elif args.command == "advance-gaussian":
        print(json.dumps(advance_gaussian(args.run_dir), indent=2))
    elif args.command == "plan-gaussian":
        print(json.dumps(advance_gaussian(args.run_dir, submit=False), indent=2))
    else:
        print(json.dumps(advance_orca(args.run_dir, args.chunk), indent=2))


if __name__ == "__main__":
    main()
