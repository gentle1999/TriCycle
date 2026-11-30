"""Process-parallel product-backward generation and g-xTB route-minimum handoff.

This module prepares geometries only. It never submits DPA or other cloud jobs.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import faulthandler
import gzip
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib
import traceback
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .product_backward import ProductBackwardConfig, _json_value

_ENERGY = re.compile(r"TOTAL ENERGY\s+([-+0-9.Ee]+)\s+Eh", re.IGNORECASE)


@dataclass(frozen=True)
class BatchRequest:
    routes_csv: str
    output_dir: str
    gxtb_binary: str
    gxtb_sha256: str
    workers: int = 16
    energy_timeout: float = 300.0
    max_retries: int = 2
    product_backward: ProductBackwardConfig = field(
        default_factory=lambda: ProductBackwardConfig(num_threads=1)
    )

    def __post_init__(self) -> None:
        for key in ("routes_csv", "output_dir", "gxtb_binary"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError(f"{key} must be a nonempty path")
        if not re.fullmatch(r"[a-f0-9]{64}", self.gxtb_sha256):
            raise ValueError("gxtb_sha256 must bind the executable")
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError("workers must be positive")
        if (type(self.energy_timeout) not in (float, int)
                or not math.isfinite(self.energy_timeout) or self.energy_timeout <= 0):
            raise ValueError("energy_timeout must be finite and positive")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if self.product_backward.num_threads != 1:
            raise ValueError("Batch workers require num_threads=1; parallelism is across processes")

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> BatchRequest:
        payload = dict(value)
        if set(payload) - set(cls.__dataclass_fields__):
            raise ValueError("Unknown product-backward batch request fields")
        if "product_backward" in payload:
            payload["product_backward"] = ProductBackwardConfig.from_mapping(payload["product_backward"])
        return cls(**payload)


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _initialize() -> None:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"


def parse_energy(output: str) -> float | None:
    matches = _ENERGY.findall(output)
    energy = float(matches[-1]) if matches else None
    return energy if energy is not None and math.isfinite(energy) else None


def _single_point(xyz: str, request: BatchRequest, charge: int, directory: Path) -> dict[str, Any]:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        Path(temporary, "candidate.xyz").write_text(xyz)
        command = [request.gxtb_binary, "candidate.xyz", "--gxtb", "--sp", "--chrg", str(charge)]
        try:
            result = subprocess.run(command, cwd=temporary, capture_output=True,
                                    text=True, timeout=request.energy_timeout, check=False)
            output = result.stdout + "\n" + result.stderr
            energy = parse_energy(output)
            success = result.returncode == 0 and energy is not None
            error = "" if success else f"g-xTB return code {result.returncode}; missing/invalid energy"
        except subprocess.TimeoutExpired as exc:
            output = str(exc.stdout or "") + "\n" + str(exc.stderr or "")
            success, energy, error = False, None, f"timeout after {request.energy_timeout}s"
    return {"success": success, "energy_hartree": energy, "error": error,
            "wall_seconds": time.monotonic() - started, "output": output}


def choose_minimum(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in candidates if row["success"]
             and row["energy_hartree"] is not None and math.isfinite(row["energy_hartree"])]
    if not valid:
        raise ValueError("No finite successful g-xTB TS energy; route has no selected geometry")
    return min(valid, key=lambda row: (row["energy_hartree"], row["candidate_index"]))


def _worker(route: dict[str, str], payload: dict[str, Any], attempt_name: str) -> dict[str, Any]:
    from rdkit import Chem

    from .product_geometry.embedding import record_embedding_attempts
    from .product_geometry.pipeline import generate_paths
    from .product_geometry.precursors import sample_precursors
    from .reaction_profile import Reaction

    request = BatchRequest.from_mapping(payload)
    index = int(route["reaction_index"])
    folder = Path(request.output_dir) / "routes" / f"{index:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder / attempt_name
    xyz_path = Path(request.output_dir) / "xyz" / f"route-{index:06d}_ts.xyz"
    if xyz_path.exists():
        # A crash between publishing XYZ and its terminal record is not a
        # verified selection. Preserve those bytes outside the submission set.
        xyz_path.replace(attempt / "interrupted-selected.xyz")
    started = time.monotonic()
    record: dict[str, Any] = {**route, "reaction_index": index, "worker_pid": os.getpid(),
                              "status": "failed", "attempt": attempt.name}
    try:
        reaction = Reaction.from_rxn_smiles(
            route["mapped_reaction_smiles"], preserve_kekule=True
        )
        cache_dir = (Path(request.product_backward.precursor_cache_dir)
                     if request.product_backward.precursor_cache_dir else
                     Path(request.output_dir) / "precursor-cache")
        precursors = sample_precursors(reaction.merged_reactants, request.product_backward,
                                       cache_dir, max_retries=request.max_retries)
        _save(attempt / "precursors.json", [sample.to_record() for sample in precursors])
        record["precursor_status"] = [sample.status for sample in precursors]
        with record_embedding_attempts() as embedding_records:
            try:
                result, resolved = generate_paths(reaction, request.product_backward)
            finally:
                _save(attempt / "embedding.json", embedding_records)
        candidates = []
        structures = []
        with gzip.open(attempt / "gxtb-outputs.jsonl.gz", "wt") as logs:
            for candidate_index, guess in enumerate(result.guesses):
                mol = guess.transition_state
                atoms = list(mol.GetAtoms())
                maps = [a.GetAtomMapNum() for a in atoms]
                if maps != sorted(maps) or len(set(maps)) != len(maps) or min(maps) <= 0:
                    raise ValueError("TS atom map order is not canonical and complete")
                charge = sum(a.GetFormalCharge() for a in atoms)
                if charge != 0:
                    raise ValueError("The bound DPA task contract requires neutral structures")
                xyz = Chem.MolToXYZBlock(mol)
                lines = xyz.splitlines()
                lines[1] = "rxn_smiles=" + route["mapped_reaction_smiles"]
                xyz = "\n".join(lines) + "\n"
                energy = _single_point(xyz, request, charge, attempt)
                logs.write(json.dumps({"candidate_index": candidate_index, **energy}) + "\n")
                energy.pop("output")
                candidates.append({"candidate_index": candidate_index, **energy})
                structures.append({"candidate_index": candidate_index, "xyz": xyz,
                                   "atom_maps": maps, "metadata": _json_value(guess.metadata),
                                   "inherited_product_energy": mol.GetConformer().GetDoubleProp("Energy")})
        with gzip.open(attempt / "candidates.json.gz", "wt") as stream:
            json.dump(_json_value({"structures": structures, "energies": candidates,
                                  "resolved_parameters": resolved, "metadata": result.metadata}),
                      stream, allow_nan=False)
        winner = choose_minimum(candidates)
        xyz_path.write_text(structures[winner["candidate_index"]]["xyz"])
        record.update(status="succeeded", candidate_count=len(candidates),
                      failed_energy_candidates=sum(not c["success"] for c in candidates),
                      selected_candidate=winner["candidate_index"],
                      energy_hartree=winner["energy_hartree"],
                      xyz=str(xyz_path.relative_to(Path(request.output_dir))),
                      xyz_sha256=_sha(xyz_path))
    except Exception as exc:
        (attempt / "failure.log").write_text(traceback.format_exc())
        record.update(error=f"{type(exc).__name__}: {exc}")
    record["wall_seconds"] = time.monotonic() - started
    record["files"] = {str(p.relative_to(folder)): _sha(p)
                       for p in attempt.iterdir() if p.is_file()}
    return record


def _child(route: dict[str, str], payload: dict[str, Any], attempt_name: str) -> None:
    """Isolate native libraries and capture diagnostics outside the coordinator."""
    os.setsid()
    _initialize()
    folder = Path(payload["output_dir"]) / "routes" / f"{int(route['reaction_index']):06d}"
    attempt = folder / attempt_name
    with (attempt / "process.log").open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        faulthandler.enable(file=log, all_threads=True)
        try:
            record = _worker(route, payload, attempt_name)
        except BaseException as exc:
            traceback.print_exc(file=log)
            record = {**route, "reaction_index": int(route["reaction_index"]),
                      "worker_pid": os.getpid(), "attempt": attempt_name,
                      "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        _save(attempt / "outcome.json", record)
        faulthandler.disable()


def _run_route(route: dict[str, str], payload: dict[str, Any], *,
               target: Callable[..., None] = _child) -> dict[str, Any]:
    """Retry one route without cancelling any other running route.

    Attempt directories are durable retry counters, including attempts interrupted
    before an outcome was published. Terminal records are published by the parent.
    The injectable child target supports real-process fault tests only.
    """
    request = BatchRequest.from_mapping(payload)
    folder = Path(request.output_dir) / "routes" / f"{int(route['reaction_index']):06d}"
    folder.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    attempts = sorted(folder.glob("attempt-*"))
    record: dict[str, Any] = {**route, "reaction_index": int(route["reaction_index"]),
                              "status": "failed", "error": "Retry budget exhausted by prior attempts",
                              "attempt": attempts[-1].name if attempts else ""}
    for number in range(len(attempts), request.max_retries + 1):
        attempt = folder / f"attempt-{number:03d}"
        attempt.mkdir(exist_ok=False)
        started = time.monotonic()
        process = context.Process(target=target, args=(route, payload, attempt.name))
        try:
            process.start()
        except OSError as exc:
            record.update(attempt=attempt.name, error=f"Process launch failed: {exc}")
            _save(attempt / "process-exit.json", {"error": str(exc), "pid": None})
            continue
        # A join can return before the exit status becomes visible when this
        # supervisor thread is interrupted by a child signal. Do not close or
        # classify the child until the native process has actually exited.
        while process.exitcode is None:
            process.join(timeout=1)
        exitcode, pid = process.exitcode, process.pid
        # Clean up only descendants of this route, e.g. a g-xTB subprocess left
        # behind by a native crash. Other route process groups are untouched.
        if pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGTERM)
        process.close()
        details = {"pid": pid, "exitcode": exitcode,
                   "signal": signal.Signals(-exitcode).name if exitcode and exitcode < 0 else None,
                   "wall_seconds": time.monotonic() - started}
        _save(attempt / "process-exit.json", details)
        outcome = attempt / "outcome.json"
        if exitcode == 0 and outcome.exists():
            record = json.loads(outcome.read_text())
        else:
            record = {**route, "reaction_index": int(route["reaction_index"]),
                      "worker_pid": pid, "attempt": attempt.name, "status": "failed",
                      "error": f"Child exited without a valid outcome: {details}"}
        record["wall_seconds"] = details["wall_seconds"]
        if record["status"] == "succeeded":
            break
    record["attempt_count"] = len(list(folder.glob("attempt-*")))
    record["retries_used"] = max(0, record["attempt_count"] - 1)
    xyz = Path(request.output_dir) / "xyz" / f"route-{int(route['reaction_index']):06d}_ts.xyz"
    if record["status"] != "succeeded" and xyz.exists():
        xyz.replace(folder / "unverified-selected.xyz")
    record["files"] = {str(p.relative_to(folder)): _sha(p)
                       for p in folder.rglob("*") if p.is_file() and p != folder / "result.json"}
    _save(folder / "result.json", record)
    return record


def recover(request: BatchRequest, source: Path, *, allow_worker_change: bool = False,
            allow_route_subset: bool = False, allow_route_reselection: bool = False) -> dict[str, Any]:
    """Import verified results into a fresh execution after a supervisor repair.

    Only this batch orchestration module and the retry budget may differ, unless
    an explicitly authorized worker-count change is requested. Chemical
    implementation, environment, routes, executable and all numerical settings
    must match. An explicitly authorized route subset may renumber unchanged
    source identities, retaining all attempt evidence and retry counters.
    The original run and its bindings remain immutable.
    """
    if allow_route_subset and allow_route_reselection:
        raise ValueError('Choose either a route subset or a fresh reselection')
    remap_routes = allow_route_subset or allow_route_reselection
    if (source / ".coordinator.lock").exists():
        raise ValueError("Recovery source is still locked")
    original = json.loads((source / "manifest.json").read_text())
    if original["status"] not in {"interrupted", "partial", "completed_with_failures", "succeeded"}:
        raise ValueError("Recovery requires an inactive source")
    current = _bindings(request)
    before, after = dict(original["bindings"]), dict(current)
    mutable = {"output_dir", "max_retries"}
    if allow_worker_change:
        mutable.add("workers")
    if remap_routes:
        mutable.add("routes_csv")
    ignored_implementations = {"product_backward_batch.py"}
    if allow_route_reselection:
        # The stock selector is not called by geometry generation. Record its
        # changed binding while retaining all reaction/geometry implementations.
        ignored_implementations.add("stratified_substrate_selection.py")
    for binding in (before, after):
        binding["request"] = {k: v for k, v in binding["request"].items()
                              if k not in mutable}
        binding["implementation"] = {k: v for k, v in binding["implementation"].items()
                                     if k not in ignored_implementations}
        if allow_route_reselection:
            binding['request']['product_backward'] = {
                k: v for k, v in binding['request']['product_backward'].items()
                if k != 'precursor_cache_dir'}
        if remap_routes:
            binding.pop("routes_sha256")
    if before != after:
        raise ValueError("Recovery would change scientific bindings")
    source_csv = Path(original["bindings"]["request"]["routes_csv"])
    if _sha(source_csv) != original["bindings"]["routes_sha256"]:
        raise ValueError("Recovery source route ledger changed")
    source_routes = {r["reaction_id"]: r for r in _read_routes(source_csv)}
    routes = _read_routes(Path(request.routes_csv))
    mapping = []
    for route in routes:
        prior_route = source_routes.get(route["reaction_id"])
        if prior_route is None and allow_route_reselection:
            continue
        identity = {k: v for k, v in route.items() if k != "reaction_index"}
        if prior_route is None or identity != {k: v for k, v in prior_route.items()
                                               if k != "reaction_index"}:
            raise ValueError("Recovery subset must contain unchanged source route identities")
        mapping.append({"reaction_id": route["reaction_id"],
                        "source_index": int(prior_route["reaction_index"]),
                        "destination_index": int(route["reaction_index"])})
    output = Path(request.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "xyz").mkdir()
    reused = 0
    reused_failures = 0
    imported_pending = 0
    for route in routes:
        prior_route = source_routes.get(route["reaction_id"])
        if prior_route is None:
            continue
        old = source / "routes" / f"{int(prior_route['reaction_index']):06d}"
        if not old.exists():
            continue
        record = _cached(prior_route, source)
        new = output / "routes" / f"{int(route['reaction_index']):06d}"
        shutil.copytree(old, new)
        if record is None:
            imported_pending += 1
        elif record['status'] != 'succeeded':
            reused_failures += 1
        if record is not None and remap_routes:
            record = dict(record, reaction_index=int(route["reaction_index"]))
            if record["status"] == "succeeded":
                record["xyz"] = f"xyz/route-{int(route['reaction_index']):06d}_ts.xyz"
            _save(new / "result.json", record)
        if record is not None and record["status"] == "succeeded":
            original_record = json.loads((old / "result.json").read_text())
            shutil.copy2(source / original_record["xyz"], output / record["xyz"])
            reused += 1
        elif record is not None and len(list(new.glob("attempt-*"))) < request.max_retries + 1:
            # Keep the old terminal record as evidence, allowing remaining
            # attempts under the now-authorized per-route retry budget.
            archive = new / f"prior-result-{len(list(new.glob('prior-result*.json'))):03d}.json"
            (new / "result.json").rename(archive)
        orphan = source / "xyz" / f"route-{int(prior_route['reaction_index']):06d}_ts.xyz"
        if record is None and orphan.exists():
            shutil.copy2(orphan, new / "prior-unverified-selected.xyz")
    receipt = {"source": str(source.resolve()), "source_manifest_sha256": _sha(source / "manifest.json"),
               "source_bindings": original["bindings"], "reused_successes": reused,
               "max_retries": request.max_retries, "allow_worker_change": allow_worker_change,
               "allow_route_subset": allow_route_subset, "route_mapping": mapping,
               "allow_route_reselection": allow_route_reselection,
               "ignored_implementation_comparisons": sorted(ignored_implementations),
               "reused_failures": reused_failures, "imported_pending": imported_pending,
               "new_routes": len(routes) - len(mapping),
               "excluded_routes": len(source_routes) - len(mapping),
               "previous_workers": original["bindings"]["request"]["workers"],
               "workers": request.workers}
    _save(output / "recovery.json", receipt)
    _save(output / "manifest.json", {"status": "recovered", "bindings": current})
    return receipt


def _read_routes(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    required = {"reaction_index", "reaction_id", "pair_id", "ene_id", "diene_id",
                "mapped_reaction_smiles"}
    if not rows or not required <= set(rows[0]):
        raise ValueError("Expected a complete enumeration route ledger")
    if [int(r["reaction_index"]) for r in rows] != list(range(len(rows))):
        raise ValueError("Route indices must be complete and ordered from zero")
    if len({r["reaction_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate reaction IDs")
    return rows


def _bindings(request: BatchRequest) -> dict[str, Any]:
    root = Path(__file__).parent
    return {"request": asdict(request), "routes_sha256": _sha(Path(request.routes_csv)),
            "implementation": {str(p.relative_to(root)): _sha(p)
                               for p in sorted(root.rglob("*.py"))},
            "runtime": {name: importlib.metadata.version(name)
                        for name in ("rdkit", "numpy", "ase", "gfnff", "joblib", "scipy")}}


def _cached(route: dict[str, str], output: Path) -> dict[str, Any] | None:
    folder = output / "routes" / f"{int(route['reaction_index']):06d}"
    if not (folder / "result.json").exists():
        return None
    record = json.loads((folder / "result.json").read_text())
    if any(record[k] != v for k, v in route.items() if k != "reaction_index"):
        raise ValueError("Cached route identity changed")
    for name, digest in record["files"].items():
        if _sha(folder / name) != digest:
            raise ValueError("Cached route evidence changed")
    if record["status"] == "succeeded" and _sha(output / record["xyz"]) != record["xyz_sha256"]:
        raise ValueError("Cached selected XYZ changed")
    return record


def _ledger(output: Path, rows: list[dict[str, Any]], name: str, fields: list[str]) -> None:
    with (output / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: int(r["reaction_index"])))


def verify_handoff(output: Path, *, allow_partial: bool = False,
                   routes_csv: Path | None = None) -> list[dict[str, Any]]:
    """Verify terminal evidence and rederive each selected energy minimum."""
    state = json.loads((output / "manifest.json").read_text())
    allowed = {"succeeded", "completed_with_failures"}
    if allow_partial:
        allowed.add("partial")
    if state["status"] not in allowed or (output / ".coordinator.lock").exists():
        raise ValueError("Handoff requires a completed, unlocked batch or an explicit partial pilot")
    source = routes_csv or Path(state["bindings"]["request"]["routes_csv"])
    if _sha(source) != state["bindings"]["routes_sha256"]:
        raise ValueError("Handoff route ledger changed")
    selected = []
    completed = 0
    for route in _read_routes(source):
        record = _cached(route, output)
        if record is None:
            continue
        completed += 1
        if record["status"] != "succeeded":
            continue
        folder = output / "routes" / f"{int(route['reaction_index']):06d}" / record["attempt"]
        with gzip.open(folder / "candidates.json.gz", "rt") as stream:
            evidence = json.load(stream)
        winner = choose_minimum(evidence["energies"])
        if (winner["candidate_index"] != record["selected_candidate"]
                or winner["energy_hartree"] != record["energy_hartree"]):
            raise ValueError("Selected TS is not the recorded finite-energy minimum")
        xyz = output / record["xyz"]
        if xyz.read_text() != evidence["structures"][winner["candidate_index"]]["xyz"]:
            raise ValueError("Selected TS coordinates differ from the ranked candidate")
        selected.append({**record, "xyz": str(xyz.resolve())})
    if completed != state["completed"] or len(selected) != state["selected"]:
        raise ValueError("Terminal route counts differ from the batch manifest")
    if {str(p.resolve()) for p in (output / "xyz").glob("*.xyz")} != {r["xyz"] for r in selected}:
        raise ValueError("Unverified or missing XYZ in the handoff directory")
    return selected


def run(request: BatchRequest, *, limit: int | None = None) -> dict[str, Any]:
    """Resume verified terminal records; a pilot limit leaves the batch partial."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive")
    routes = _read_routes(Path(request.routes_csv))
    binary = Path(request.gxtb_binary)
    if _sha(binary) != request.gxtb_sha256:
        raise ValueError("g-xTB executable checksum mismatch")
    probe = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=30)
    if probe.returncode or "--gxtb" not in probe.stdout + probe.stderr:
        raise ValueError("Expected the g-xTB-enabled executable")
    bindings = _bindings(request)
    output = Path(request.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".coordinator.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        manifest = output / "manifest.json"
        if manifest.exists():
            prior = json.loads(manifest.read_text())
            if prior["bindings"] != bindings:
                raise ValueError("Batch input, implementation, environment or request changed")
        elif any(p.name != lock.name for p in output.iterdir()):
            raise ValueError("New batch requires an empty output directory")
        (output / "xyz").mkdir(exist_ok=True)
        records, pending = [], []
        for route in routes:
            cached = _cached(route, output)
            if cached is not None:
                records.append(cached)
            else:
                pending.append(route)
        planned = pending[:limit] if limit is not None else pending
        state: dict[str, Any] = {"schema": "tricycle.product-backward-batch/v1",
            "status": "running", "bindings": bindings, "routes": len(routes),
            "workers": request.workers, "parallelism": "spawned processes; one thread per process",
            "max_retries": request.max_retries, "failure_isolation": "one child process per route attempt",
            "ranking": "minimum finite successful g-xTB TS single-point energy; candidate index ties",
            "production_optimization_submitted": False}

        def checkpoint() -> None:
            selected = [r for r in records if r["status"] == "succeeded"]
            state.update(completed=len(records), selected=len(selected),
                         failed=len(records) - len(selected),
                         covered_pairs=len({r["pair_id"] for r in selected}),
                         covered_ene=len({r["ene_id"] for r in selected}),
                         covered_diene=len({r["diene_id"] for r in selected}))
            _save(manifest, state)

        checkpoint()
        # Threads only supervise independent OS processes; chemistry runs in
        # at most `workers` spawned, single-threaded children. A native crash
        # cannot poison another route's process or its supervisor.
        with ThreadPoolExecutor(max_workers=request.workers) as pool:
            iterator = iter(planned)
            futures: dict[Future[dict[str, Any]], dict[str, str]] = {}

            def fill() -> None:
                while len(futures) < 2 * request.workers:
                    route = next(iterator, None)
                    if route is None:
                        break
                    futures[pool.submit(_run_route, route, asdict(request))] = route

            fill()
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    records.append(future.result())
                    del futures[future]
                checkpoint()
                print(f"Completed {state['completed']}/{len(routes)} routes; "
                      f"selected={state['selected']} failed={state['failed']}", flush=True)
                fill()
        selected = [r for r in records if r["status"] == "succeeded"]
        failed = [r for r in records if r["status"] != "succeeded"]
        fields = ["reaction_index", "reaction_id", "pair_id", "ene_id", "diene_id"]
        _ledger(output, selected, "selected-routes.csv", fields + ["selected_candidate",
                "energy_hartree", "candidate_count", "failed_energy_candidates", "xyz", "xyz_sha256"])
        _ledger(output, failed, "failed-routes.csv", fields + ["error", "attempt"])
        state["status"] = ("partial" if len(records) < len(routes) else
                           "completed_with_failures" if failed else "succeeded")
        state["missing_ene"] = sorted({r["ene_id"] for r in routes} - {r["ene_id"] for r in selected})
        state["missing_diene"] = sorted({r["diene_id"] for r in routes} - {r["diene_id"] for r in selected})
        checkpoint()
        return state
    except BaseException:
        if "state" in locals():
            state.update(status="interrupted", error=traceback.format_exc())
            _save(manifest, state)
        raise
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run"))
    parser.add_argument("request", type=Path)
    parser.add_argument("--limit", type=int, help="Only execute this many pending routes; retain partial status")
    parser.add_argument("--recover-from", type=Path, help="Import an inactive run into a fresh output")
    parser.add_argument("--allow-worker-change", action="store_true",
                        help="Explicitly authorized worker-count change during recovery")
    parser.add_argument("--allow-route-subset", action="store_true",
                        help="Explicitly authorized subset of unchanged source reactions")
    parser.add_argument("--allow-route-reselection", action="store_true",
                        help="Reuse matching unchanged reactions in an authorized new selection")
    args = parser.parse_args()
    if args.allow_worker_change and args.recover_from is None:
        parser.error("--allow-worker-change requires --recover-from")
    if args.allow_route_subset and args.recover_from is None:
        parser.error("--allow-route-subset requires --recover-from")
    if args.allow_route_reselection and args.recover_from is None:
        parser.error("--allow-route-reselection requires --recover-from")
    request = BatchRequest.from_mapping(tomllib.loads(args.request.read_text()))
    if args.recover_from is not None and args.command == "run":
        recover(request, args.recover_from, allow_worker_change=args.allow_worker_change,
                allow_route_subset=args.allow_route_subset,
                allow_route_reselection=args.allow_route_reselection)
    result = ({"status": "planned", "request": asdict(request), "inputs_accessed": False,
               "submits_optimization": False} if args.command == "plan"
              else run(request, limit=args.limit))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
