"""Partition future substrate QM chunks between PBS and Bohr workers.

The selection uses an observed PBS slot count and a Bohr worker count. Bohr
partitions then balance a deterministic atom-count cubed cost estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from . import substrate_qm_staged as staged
from .substrate_qm import _atomic_json, _identity, _rows, _sha256


def choose_chunks(counts: list[int], *, bohr_workers: int,
                  pbs_slots: int) -> tuple[list[int], list[int]]:
    """Assign a whole-chunk tail to Bohr without moving the active first chunk."""
    if len(counts) < 3 or bohr_workers < 1 or pbs_slots < 1:
        raise ValueError("hybrid allocation requires both platforms and future chunks")
    target = sum(counts[1:]) * bohr_workers / (bohr_workers + pbs_slots)
    selected = 0
    first = len(counts)
    while first > 2:
        candidate = selected + counts[first - 1]
        if selected and abs(candidate - target) > abs(selected - target):
            break
        selected = candidate
        first -= 1
    return list(range(first)), list(range(first, len(counts)))


def prepare(run_dir: Path, target_dir: Path, *, bohr_workers: int,
            pbs_slots: int, smoke_index: int, smoke_conformer: int,
            extra_smoke_tasks: tuple[tuple[int, int], ...] = ()) -> dict[str, Any]:
    """Write disjoint immutable platform assignments and Bohr worker inputs."""
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError("hybrid allocation directory must be empty")
    request = staged._request(target_dir)
    source = json.loads((target_dir / "gaussian-submission.json").read_text())
    chunks = source["chunks"]
    if source["task_count"] != sum(item["task_count"] for item in chunks):
        raise ValueError("original Gaussian task inventory is incomplete")
    if [item["chunk"] for item in chunks] != list(range(len(chunks))):
        raise ValueError("Gaussian chunks are not sequential")
    pbs_chunks, bohr_chunks = choose_chunks(
        [item["task_count"] for item in chunks],
        bohr_workers=bohr_workers, pbs_slots=pbs_slots,
    )
    if not bohr_chunks or len(pbs_chunks) < 2:
        raise ValueError("hybrid assignment must retain future PBS and Bohr work")
    old = json.loads((target_dir / "throttle-migration-cancellation.json").read_text())
    if set(old["cancelled_gaussian_arrays"]) != {
        item["gaussian_array"] for item in chunks
    }:
        raise ValueError("original bulk arrays are not all cancelled")
    rows = _rows(Path(request["original_dir"]))
    sampling_cache: dict[int, tuple[dict[str, Any], str]] = {}
    tasks: list[tuple[int, dict[str, Any]]] = []
    maps = []
    smoke_tasks = {(smoke_index, smoke_conformer), *extra_smoke_tasks}
    if len(smoke_tasks) != 1 + len(extra_smoke_tasks):
        raise ValueError("smoke tasks must be unique")
    smoke_seen: set[tuple[int, int]] = set()
    for chunk in bohr_chunks:
        path = target_dir / "tasks" / f"gaussian-{chunk:03d}.json"
        mapping = json.loads(path.read_text())
        if len(mapping) != chunks[chunk]["task_count"]:
            raise ValueError(f"Gaussian task map differs for chunk {chunk}")
        maps.append({"chunk": chunk, "task_count": len(mapping), "sha256": _sha256(path)})
        for item in mapping:
            index = item["index"]
            if index not in sampling_cache:
                sampling_path = (target_dir / "results" /
                                 _identity(index, rows[index]) / "sampling.json")
                contents = sampling_path.read_bytes()
                sampling_cache[index] = (
                    json.loads(contents), hashlib.sha256(contents).hexdigest()
                )
            sampling, sampling_hash = sampling_cache[index]
            if not sampling.get("complete"):
                raise ValueError(f"sampling is incomplete for substrate {index}")
            conformer = sampling["conformers"][item["conformer"]]
            payload = {
                "index": index, "conformer": item["conformer"],
                "name": conformer["name"], "charge": sampling["charge"],
                "multiplicity": sampling["multiplicity"],
                "coordinates": conformer["coordinates"],
                "sampling_sha256": sampling_hash,
            }
            task_key = (index, item["conformer"])
            if task_key in smoke_tasks:
                if task_key in smoke_seen:
                    raise ValueError("smoke task appears more than once")
                smoke_seen.add(task_key)
                continue
            tasks.append((len(conformer["coordinates"]) ** 3, payload))
    if smoke_seen != smoke_tasks:
        raise ValueError("chemical smoke task is outside Bohr assignment")
    if len(tasks) < bohr_workers:
        raise ValueError("too few tasks to populate Bohr workers")
    bins: list[list[dict[str, Any]]] = [[] for _ in range(bohr_workers)]
    heap = [(0, worker) for worker in range(bohr_workers)]
    heapq.heapify(heap)
    for cost, task in sorted(tasks, key=lambda item: (-item[0], item[1]["name"])):
        load, worker = heapq.heappop(heap)
        bins[worker].append(task)
        heapq.heappush(heap, (load + cost, worker))
    run_dir.mkdir(parents=True, exist_ok=True)
    partitions = run_dir / "partitions"
    partitions.mkdir()
    partition_rows = []
    for worker, assigned in enumerate(bins):
        name = f"partition-{worker:03d}.json"
        path = partitions / name
        _atomic_json(path, {
            "schema_version": "substrate-qm-bohr-partition-v1",
            "gaussian_route": request["gaussian_route"],
            "orca_route": request["orca_route"],
            "substrate_qm_sha256": _sha256(
                target_dir / "source" / "tricycle-reactionopt" / "src" /
                "tricycle_reactionopt" / "substrate_qm.py"
            ),
            "tasks": assigned,
        })
        partition_rows.append({"worker": worker, "file": name,
                               "task_count": len(assigned), "sha256": _sha256(path)})
    manifest: dict[str, Any] = {
        "schema_version": "substrate-qm-hybrid-allocation-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "target_dir": str(target_dir.resolve()),
        "target_request_sha256": _sha256(target_dir / "request.json"),
        "source_submission_sha256": _sha256(target_dir / "gaussian-submission.json"),
        "source_cancellation_sha256": _sha256(
            target_dir / "throttle-migration-cancellation.json"
        ),
        "pbs_slots_observed": pbs_slots, "bohr_workers": bohr_workers,
        "pbs_chunks": pbs_chunks, "bohr_chunks": bohr_chunks,
        "pbs_task_count": sum(chunks[chunk]["task_count"] for chunk in pbs_chunks),
        "bohr_task_count": len(tasks),
        "bohr_smoke_tasks": [
            {"index": index, "conformer": conformer}
            for index, conformer in sorted(smoke_tasks)
        ],
        "bohr_chunk_maps": maps, "partitions": partition_rows,
    }
    _atomic_json(run_dir / "allocation.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("target_dir", type=Path)
    parser.add_argument("--bohr-workers", type=int, required=True)
    parser.add_argument("--pbs-slots", type=int, required=True)
    parser.add_argument("--smoke-index", type=int, required=True)
    parser.add_argument("--smoke-conformer", type=int, required=True)
    parser.add_argument("--extra-smoke-task", action="append", default=[],
                        help="Additional index:conformer to omit from the main batch")
    args = parser.parse_args()
    parsed = tuple(tuple(map(int, item.split(":"))) for item in args.extra_smoke_task)
    if any(len(item) != 2 for item in parsed):
        raise ValueError("extra smoke tasks must be index:conformer pairs")
    extra: tuple[tuple[int, int], ...] = tuple((item[0], item[1]) for item in parsed)
    print(json.dumps(prepare(
        args.run_dir, args.target_dir, bohr_workers=args.bohr_workers,
        pbs_slots=args.pbs_slots, smoke_index=args.smoke_index,
        smoke_conformer=args.smoke_conformer, extra_smoke_tasks=extra,
    ), indent=2))


if __name__ == "__main__":
    main()
