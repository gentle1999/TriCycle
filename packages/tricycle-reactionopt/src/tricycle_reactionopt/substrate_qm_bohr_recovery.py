"""Inventory stopped Bohr workers and prepare lossless substrate QM continuation.

Accepted Gaussian logs are independently revalidated and become ORCA-only
tasks. Unstarted or interrupted Gaussian work remains a Gaussian task. Completed
scientific failures stay in the failure ledger for the existing rescue policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
from pathlib import Path
from typing import Any

from . import substrate_qm as protocol


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _source_task(task: dict[str, Any], results: Path, job_id: str) -> tuple[str, dict[str, Any]]:
    name = task["name"]
    task_dir = results / name
    status_path = task_dir / "status.json"
    status = _read_json(status_path) if status_path.exists() else None
    if status is not None:
        for field in ("name", "index", "conformer", "sampling_sha256"):
            if status.get(field) != task[field]:
                raise ValueError(f"source status identity differs for {name}: {field}")
    log_path = task_dir / f"{name}.log"
    if not log_path.exists():
        if status is not None and status.get("gaussian") == "accepted":
            raise ValueError(f"accepted Gaussian log is missing: {name}")
        if status is not None and status.get("complete"):
            return "gaussian_rejected", {"reason": status.get("gaussian_reason", "missing log")}
        return "fresh", {}
    log_bytes = log_path.read_bytes()
    log_hash = hashlib.sha256(log_bytes).hexdigest()
    if status is not None and status.get("gaussian_log_sha256") not in (None, log_hash):
        raise ValueError(f"Gaussian log hash differs for {name}")
    try:
        frequencies, optimized = protocol.validate_gaussian(
            log_bytes.decode(errors="replace"), len(task["coordinates"]),
        )
    except ValueError as exc:
        if status is not None and status.get("gaussian") == "accepted":
            raise ValueError(f"accepted Gaussian fails revalidation: {name}") from exc
        if status is not None and status.get("complete"):
            return "gaussian_rejected", {"reason": str(exc), "gaussian_log_sha256": log_hash}
        return "fresh", {"incomplete_gaussian_log_sha256": log_hash}
    if status is not None and status.get("minimum_frequency_cm-1") not in (
        None, min(frequencies)
    ):
        raise ValueError(f"Gaussian minimum frequency differs for {name}")
    provenance = {
        "optimized_coordinates": optimized,
        "minimum_frequency_cm-1": min(frequencies),
        "gaussian_log_sha256": log_hash,
        "source_job_id": job_id,
    }
    if status is not None and status.get("orca") == "accepted":
        output = task_dir / f"{name}.orcaout"
        if not output.exists():
            raise ValueError(f"accepted ORCA output is missing: {name}")
        energy = protocol.validate_orca(output.read_text(errors="replace"))
        if status.get("orca_energy_hartree") != energy:
            raise ValueError(f"accepted ORCA energy differs for {name}")
        return "complete", {**provenance, "orca_energy_hartree": energy}
    return "orca_only", provenance


def _task_source(partition: Path, results: Path, job_id: str,
                 expected_sha256: str | None = None) -> list[tuple[dict[str, Any], Path, str]]:
    if expected_sha256 is not None and protocol._sha256(partition) != expected_sha256:
        raise ValueError(f"partition hash differs: {partition}")
    data = _read_json(partition)
    if data["schema_version"] != "substrate-qm-bohr-partition-v1":
        raise ValueError(f"unsupported source partition: {partition}")
    if data["gaussian_route"] != protocol.GAUSSIAN_ROUTE or data["orca_route"] != protocol.ORCA_ROUTE:
        raise ValueError(f"source chemistry routes differ: {partition}")
    return [(task, results, job_id) for task in data["tasks"]]


def _partition(tasks: list[dict[str, Any]], limit: int) -> list[list[dict[str, Any]]]:
    if limit < 1:
        raise ValueError("tasks per worker must be positive")
    count = (len(tasks) + limit - 1) // limit
    if not count:
        return []
    bins: list[list[dict[str, Any]]] = [[] for _ in range(count)]
    heap = [(0, index) for index in range(count)]
    heapq.heapify(heap)
    for task in sorted(tasks, key=lambda item: (-len(item["coordinates"]) ** 3, item["name"])):
        load, index = heapq.heappop(heap)
        bins[index].append(task)
        if len(bins[index]) < limit:
            heapq.heappush(heap, (load + len(task["coordinates"]) ** 3, index))
    return bins


def prepare(
    out_dir: Path, allocation_dir: Path, batch_dir: Path, *,
    smoke_name: str,
    tasks_per_worker: int = 20,
    smoke_sources: tuple[tuple[Path, Path, str], ...] = (),
) -> dict[str, Any]:
    """Create a checked continuation inventory without submitting work."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("recovery output directory must be empty")
    allocation_path = allocation_dir / "allocation.json"
    allocation = _read_json(allocation_path)
    if allocation["schema_version"] != "substrate-qm-hybrid-allocation-v1":
        raise ValueError("unsupported allocation manifest")
    submit = {
        row["worker"]: row["job_id"]
        for row in csv.DictReader((batch_dir / "submit-results.tsv").open(), delimiter="\t")
    }
    source_tasks: list[tuple[dict[str, Any], Path, str]] = []
    for row in allocation["partitions"]:
        worker = f"worker-{row['worker']:03d}"
        job_id = submit[worker]
        results = batch_dir / "downloads" / f"{worker}-job-{job_id}" / job_id / "results"
        if not results.is_dir():
            raise ValueError(f"downloaded worker results are missing: {worker}")
        partition = allocation_dir / "partitions" / row["file"]
        tasks = _task_source(partition, results, job_id, row["sha256"])
        if len(tasks) != row["task_count"]:
            raise ValueError(f"partition task count differs: {worker}")
        source_tasks.extend(tasks)
    if len(source_tasks) != allocation["bohr_task_count"]:
        raise ValueError("main Bohr task inventory is incomplete")
    for partition, results, job_id in smoke_sources:
        source_tasks.extend(_task_source(partition, results, job_id))
    expected_smoke = {
        (item["index"], item["conformer"]) for item in allocation["bohr_smoke_tasks"]
    }
    supplied_smoke = {
        (task["index"], task["conformer"])
        for partition, _, _ in smoke_sources
        for task in _read_json(partition)["tasks"]
    }
    if supplied_smoke != expected_smoke:
        raise ValueError("smoke source coverage differs from the allocation")
    if len({task["name"] for task, _, _ in source_tasks}) != len(source_tasks):
        raise ValueError("duplicate conformer in continuation inventory")
    records: list[dict[str, Any]] = []
    todo: list[dict[str, Any]] = []
    smoke_task: dict[str, Any] | None = None
    for task, results, job_id in source_tasks:
        state, detail = _source_task(task, results, job_id)
        records.append({"name": task["name"], "index": task["index"],
                        "conformer": task["conformer"], "source_job_id": job_id,
                        "state": state, "detail": detail})
        if state == "fresh":
            todo.append(task)
        elif state == "orca_only":
            payload = {**task, "gaussian_reuse": detail}
            if task["name"] == smoke_name:
                smoke_task = payload
            else:
                todo.append(payload)
    if smoke_task is None:
        raise ValueError("representative smoke must be a validated ORCA-only task")
    groups = _partition(todo, tasks_per_worker)
    out_dir.mkdir(parents=True, exist_ok=True)
    partitions_dir = out_dir / "partitions"
    partitions_dir.mkdir()
    source_partition = _read_json(allocation_dir / "partitions" / allocation["partitions"][0]["file"])
    smoke_partition = out_dir / "smoke-partition.json"
    protocol._atomic_json(smoke_partition, {
        "schema_version": "substrate-qm-bohr-partition-v2",
        "gaussian_route": source_partition["gaussian_route"],
        "orca_route": source_partition["orca_route"],
        "substrate_qm_sha256": source_partition["substrate_qm_sha256"],
        "tasks": [smoke_task],
    })
    partition_rows = []
    for index, partition_tasks in enumerate(groups):
        path = partitions_dir / f"partition-{index:04d}.json"
        protocol._atomic_json(path, {
            "schema_version": "substrate-qm-bohr-partition-v2",
            "gaussian_route": source_partition["gaussian_route"],
            "orca_route": source_partition["orca_route"],
            "substrate_qm_sha256": source_partition["substrate_qm_sha256"],
            "tasks": partition_tasks,
        })
        partition_rows.append({"file": path.name, "task_count": len(partition_tasks),
                               "sha256": protocol._sha256(path)})
    protocol._atomic_json(out_dir / "inventory.json", {
        "schema_version": "substrate-qm-bohr-continuation-v1",
        "allocation_sha256": protocol._sha256(allocation_path),
        "source_batch": str(batch_dir.resolve()),
        "task_count": len(source_tasks),
        "states": {state: sum(row["state"] == state for row in records)
                   for state in ("fresh", "orca_only", "gaussian_rejected", "complete")},
        "tasks_per_worker": tasks_per_worker,
        "smoke_name": smoke_name,
        "smoke_partition_sha256": protocol._sha256(smoke_partition),
        "partitions": partition_rows,
        "records": records,
    })
    return _read_json(out_dir / "inventory.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("allocation_dir", type=Path)
    parser.add_argument("batch_dir", type=Path)
    parser.add_argument("--smoke-name", required=True)
    parser.add_argument("--tasks-per-worker", type=int, default=20)
    parser.add_argument("--smoke-source", nargs=3, action="append", default=[],
                        metavar=("PARTITION", "RESULTS", "JOB_ID"))
    args = parser.parse_args()
    smoke = tuple((Path(partition), Path(results), job_id)
                  for partition, results, job_id in args.smoke_source)
    summary = prepare(args.out_dir, args.allocation_dir, args.batch_dir,
                      smoke_name=args.smoke_name,
                      tasks_per_worker=args.tasks_per_worker, smoke_sources=smoke)
    print(json.dumps({
        "out_dir": str(args.out_dir.resolve()),
        "task_count": summary["task_count"],
        "states": summary["states"],
        "tasks_per_worker": summary["tasks_per_worker"],
        "partition_count": len(summary["partitions"]),
        "smoke_name": summary["smoke_name"],
    }, indent=2))


if __name__ == "__main__":
    main()
