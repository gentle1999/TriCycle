"""Run approved substrate rescue attempts as separate PBS stage jobs.

Embedding seeds are tried in order. A later seed is queued only after the
current seed's Gaussian and ORCA jobs have no accepted single point.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from rdkit import Chem

from . import substrate_qm_staged as staged
from .conformers import sample_conformer_ensemble
from .models import ConformerSamplingConfig
from .substrate_qm import _atomic_json, _charge_mult, _coordinates, _sha256
from .substrate_qm_recovery import _request as _recovery_request
from .substrate_qm_recovery import _source_guesses


def prepare(root: Path, recovery_dir: Path) -> None:
    if (root / "request.json").exists():
        raise ValueError("staged recovery is already prepared")
    recovery = _recovery_request(recovery_dir)
    root.mkdir(parents=True, exist_ok=True)
    _atomic_json(root / "request.json", {
        "schema_version": "substrate-qm-recovery-staged-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "recovery_dir": str(recovery_dir.resolve()),
        "recovery_request_sha256": _sha256(recovery_dir / "request.json"),
        "source_sha256": _sha256(Path(__file__)),
        "staged_source_sha256": _sha256(Path(staged.__file__)),
        "smoke_indices": recovery["smoke_indices"],
        "cases": recovery["cases"],
        "embedding_seeds": recovery["embedding_seeds"],
        "acceptance": recovery["acceptance"],
    })


def _root_request(root: Path) -> dict[str, Any]:
    request = json.loads((root / "request.json").read_text())
    if _sha256(Path(__file__)) != request["source_sha256"]:
        raise ValueError("staged rescue source changed")
    if _sha256(Path(staged.__file__)) != request["staged_source_sha256"]:
        raise ValueError("staged worker source changed")
    recovery_dir = Path(request["recovery_dir"])
    if _sha256(recovery_dir / "request.json") != request["recovery_request_sha256"]:
        raise ValueError("approved recovery request changed")
    recovery = _recovery_request(recovery_dir)
    if recovery["cases"] != request["cases"]:
        raise ValueError("approved recovery cases changed")
    return request


def _case(request: dict[str, Any], index: int) -> dict[str, Any]:
    matches = [case for case in request["cases"] if case["index"] == index]
    if len(matches) != 1:
        raise ValueError(f"unknown recovery case {index}")
    return matches[0]


def _run_path(root: Path, case: dict[str, Any], seed: int | None) -> Path:
    part = f"seed-{seed}" if seed is not None else "single"
    return root / "cases" / case["identity"] / part


def _remote(subrun: Path, command: str) -> str:
    remote = shlex.join([
        "env", f"PYTHONPATH={staged._pythonpath(subrun)}", "python3", "-m",
        "tricycle_reactionopt.substrate_qm_recovery_staged", command, str(subrun),
    ])
    return "ssh -o BatchMode=yes -o StrictHostKeyChecking=no tc6000 " + shlex.quote(remote)


def _prepare_case(root: Path, index: int, seed: int | None) -> Path:
    request = _root_request(root)
    case = _case(request, index)
    if case["category"] == "embedding_failure":
        if seed not in request["embedding_seeds"]:
            raise ValueError("embedding seed is outside approved policy")
    elif seed is not None:
        raise ValueError("seed is only valid for embedding recovery")
    subrun = _run_path(root, case, seed)
    if (subrun / "request.json").exists():
        return subrun
    subrun.mkdir(parents=True, exist_ok=True)
    if not (subrun / "source").exists():
        (subrun / "source").symlink_to(root / "source", target_is_directory=True)
    recovery_dir = Path(request["recovery_dir"])
    original_dir = Path(_recovery_request(recovery_dir)["source_dir"])
    staged.prepare(subrun, original_dir, [index])
    _atomic_json(subrun / "context.json", {
        "root": str(root), "index": index, "seed": seed,
        "category": case["category"], "identity": case["identity"],
    })
    (subrun / "sample.pbs").write_text(staged._pbs(
        subrun, "rescue_sample", 1, "04:00:00",
        f'python3 -m tricycle_reactionopt.substrate_qm_recovery_staged sample "{subrun}"',
    ))
    for stage, command in (("gaussian-gate", "advance-gaussian"),
                           ("orca-gate", "advance-orca"),
                           ("completion-gate", "advance-seed")):
        (subrun / f"{stage}.pbs").write_text(staged._pbs(
            subrun, stage.replace("-", "_"), 1, "01:00:00", _remote(subrun, command),
        ))
    return subrun


def _context(subrun: Path) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    context = json.loads((subrun / "context.json").read_text())
    root = Path(context["root"])
    request = _root_request(root)
    case = _case(request, context["index"])
    if case["identity"] != context["identity"] or case["category"] != context["category"]:
        raise ValueError("rescue case context changed")
    if subrun != _run_path(root, case, context["seed"]):
        raise ValueError("rescue run path differs from case context")
    staged._request(subrun)
    return root, request, case, context


def sample(subrun: Path) -> None:
    root, request, case, context = _context(subrun)
    staged._single_node()
    destination = subrun / "results" / case["identity"]
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "sampling.json"
    if path.exists() and json.loads(path.read_text()).get("complete"):
        return
    result: dict[str, Any] = {
        "index": case["index"], "identity": case["identity"],
        "category": case["category"], "seed": context["seed"],
        "complete": False, "conformers": [],
    }
    try:
        mol = Chem.MolFromSmiles(case["smiles"])
        if mol is None:
            raise ValueError("RDKit could not parse recovery SMILES")
        mol = Chem.AddHs(mol)
        charge, multiplicity = _charge_mult(mol)
        recovery = _recovery_request(Path(request["recovery_dir"]))
        if case["category"] == "embedding_failure":
            seed = context["seed"]
            sampled = sample_conformer_ensemble(
                mol, replace(ConformerSamplingConfig(), random_seed=seed),
                side=case["role"],
            )
            guesses = [
                (f"{case['identity']}-seed{seed}-c{number:02d}",
                 _coordinates(sampled, conformer))
                for number, conformer in enumerate(sampled.GetConformers())
            ]
        else:
            guesses = _source_guesses(case, recovery)
        if not guesses:
            raise ValueError("approved rescue produced no conformer guesses")
        result["charge"] = charge
        result["multiplicity"] = multiplicity
        result["conformers"] = [
            {"name": name, "coordinates": coordinates}
            for name, coordinates in guesses
        ]
        result["complete"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _atomic_json(path, result)


def submit_smokes(root: Path) -> dict[str, Any]:
    request = _root_request(root)
    path = root / "smoke-submission.json"
    if path.exists():
        receipt = json.loads(path.read_text())
    else:
        receipt = {"submitted_at": datetime.now().astimezone().isoformat(), "jobs": []}
    for category, index in request["smoke_indices"].items():
        if any(item["index"] == index for item in receipt["jobs"]):
            continue
        seed = request["embedding_seeds"][0] if category == "embedding_failure" else None
        subrun = _prepare_case(root, index, seed)
        jobs = staged.submit_samples(subrun)
        receipt["jobs"].append({"category": category, "index": index,
                                "run": str(subrun), **jobs})
        _atomic_json(path, receipt)
    return receipt


def advance_gaussian(subrun: Path) -> dict[str, Any]:
    _context(subrun)
    receipt = staged.advance_gaussian(subrun)
    if receipt["task_count"] == 0:
        advance_seed(subrun)
    return receipt


def advance_orca(subrun: Path) -> dict[str, Any]:
    _root, _request, _case_info, _context_info = _context(subrun)
    receipt = staged.advance_orca(subrun, 0)
    if "orca_array" in receipt:
        path = subrun / "completion-submission.json"
        if not path.exists():
            job = staged._submit([
                "qsub", "-W", f"depend=afteranyarray:{receipt['orca_array']}",
                str(subrun / "completion-gate.pbs"),
            ], subrun)
            _atomic_json(path, {"completion_gate": job, "orca_array": receipt["orca_array"]})
    else:
        advance_seed(subrun)
    return receipt


def advance_seed(subrun: Path) -> dict[str, Any]:
    root, request, case, context = _context(subrun)
    outcome_path = subrun / "round-outcome.json"
    if outcome_path.exists():
        return json.loads(outcome_path.read_text())
    destination = subrun / "results" / case["identity"]
    accepted = []
    for path in destination.glob("*.orca.json"):
        status = json.loads(path.read_text())
        if status.get("complete") and status.get("outcome") == "accepted":
            accepted.append(status["name"])
    outcome: dict[str, Any] = {
        "case_index": case["index"], "seed": context["seed"],
        "accepted_conformers": sorted(accepted),
        "completed_at": datetime.now().astimezone().isoformat(),
    }
    if accepted:
        outcome["success"] = True
    elif case["category"] == "embedding_failure":
        seeds = request["embedding_seeds"]
        position = seeds.index(context["seed"])
        if position + 1 < len(seeds):
            next_seed = seeds[position + 1]
            next_run = _prepare_case(root, case["index"], next_seed)
            outcome["next_run"] = str(next_run)
            outcome["next_seed"] = next_seed
            outcome["next_jobs"] = staged.submit_samples(next_run)
        else:
            outcome["success"] = False
    else:
        outcome["success"] = False
    _atomic_json(outcome_path, outcome)
    if "success" in outcome:
        result_dir = root / "case-results"
        result_dir.mkdir(exist_ok=True)
        _atomic_json(result_dir / f"{case['index']}.json", {
            "case_index": case["index"], "category": case["category"],
            "identity": case["identity"], "success": outcome["success"],
            "final_run": str(subrun), "accepted_conformers": outcome["accepted_conformers"],
        })
        if case["index"] in request["smoke_indices"].values():
            submit_batch_if_ready(root)
    return outcome


def submit_batch_if_ready(root: Path) -> dict[str, Any] | None:
    request = _root_request(root)
    path = root / "batch-submission.json"
    smoke_results = {}
    for category, index in request["smoke_indices"].items():
        result_path = root / "case-results" / f"{index}.json"
        if not result_path.exists():
            return None
        smoke_results[category] = json.loads(result_path.read_text())["success"]
    lock = root / "batch-submission.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        return None
    try:
        if path.exists():
            receipt = json.loads(path.read_text())
            if receipt.get("complete"):
                return receipt
        else:
            receipt = {
                "created_at": datetime.now().astimezone().isoformat(),
                "smoke_results": smoke_results, "jobs": [], "complete": False,
            }
        for case in request["cases"]:
            if case["index"] in request["smoke_indices"].values():
                continue
            if not smoke_results[case["category"]]:
                continue
            if any(item["index"] == case["index"] for item in receipt["jobs"]):
                continue
            seed = (request["embedding_seeds"][0]
                    if case["category"] == "embedding_failure" else None)
            subrun = _prepare_case(root, case["index"], seed)
            jobs = staged.submit_samples(subrun)
            receipt["jobs"].append({"index": case["index"], "run": str(subrun), **jobs})
            _atomic_json(path, receipt)
        receipt["complete"] = True
        _atomic_json(path, receipt)
        return receipt
    finally:
        os.rmdir(lock)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("recovery_dir", type=Path)
    sub.add_parser("submit-smokes").add_argument("root", type=Path)
    sub.add_parser("submit-batch-if-ready").add_argument("root", type=Path)
    for name in ("sample", "advance-gaussian", "advance-orca", "advance-seed"):
        sub.add_parser(name).add_argument("subrun", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.recovery_dir)
    elif args.command == "submit-smokes":
        print(json.dumps(submit_smokes(args.root), indent=2))
    elif args.command == "submit-batch-if-ready":
        print(json.dumps(submit_batch_if_ready(args.root), indent=2))
    elif args.command == "sample":
        sample(args.subrun)
    elif args.command == "advance-gaussian":
        print(json.dumps(advance_gaussian(args.subrun), indent=2))
    elif args.command == "advance-orca":
        print(json.dumps(advance_orca(args.subrun), indent=2))
    else:
        print(json.dumps(advance_seed(args.subrun), indent=2))


if __name__ == "__main__":
    main()
