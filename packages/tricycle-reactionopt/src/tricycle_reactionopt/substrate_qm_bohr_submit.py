"""Prepare Bohr smoke and rolling continuation batches from a checked inventory."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

from . import substrate_qm as protocol

_PROTOCOL_MEMBER = "tricycle-reactionopt/src/tricycle_reactionopt/substrate_qm.py"
_WORKER_MEMBER = "tricycle-reactionopt/src/tricycle_reactionopt/substrate_qm_bohr.py"


def _runtime(source: Path, destination: Path, expected_protocol_sha256: str) -> dict[str, str]:
    """Replace only the Bohr worker while preserving frozen chemistry source."""
    worker_bytes = Path(__file__).with_name("substrate_qm_bohr.py").read_bytes()
    found_protocol = False
    found_worker = False
    with tarfile.open(source, "r:gz") as original, tarfile.open(destination, "w:gz") as updated:
        for member in original:
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise ValueError("unsafe frozen runtime tar member")
            info = copy.copy(member)
            if member.name == _WORKER_MEMBER:
                info.size = len(worker_bytes)
                updated.addfile(info, io.BytesIO(worker_bytes))
                found_worker = True
            elif member.name == _PROTOCOL_MEMBER:
                source_file = original.extractfile(member)
                if source_file is None:
                    raise ValueError("frozen chemistry source is not a regular file")
                data = source_file.read()
                if hashlib.sha256(data).hexdigest() != expected_protocol_sha256:
                    raise ValueError("frozen chemistry source differs from allocation")
                updated.addfile(info, io.BytesIO(data))
                found_protocol = True
            else:
                updated.addfile(info, original.extractfile(member) if member.isfile() else None)
    if not found_protocol or not found_worker:
        destination.unlink(missing_ok=True)
        raise ValueError("frozen runtime lacks chemistry source or Bohr worker")
    return {"runtime_sha256": protocol._sha256(destination),
            "worker_sha256": hashlib.sha256(worker_bytes).hexdigest(),
            "protocol_sha256": expected_protocol_sha256}


def _request(
    path: Path, *, name: str, partitions: list[Path], task_counts: list[int],
    runtime: Path, worker_script: Path, image: str, group_id: str,
    project_id: str,
) -> None:
    if len(partitions) != len(task_counts) or not partitions:
        raise ValueError("Bohr worker partitions are missing")
    quote = json.dumps
    lines = [
        f"workers = {len(partitions)}",
        f"worker_script = {quote(str(worker_script.resolve()))}",
        f"project_id = {quote(project_id)}",
        'machine_type = "c16_m64_cpu"',
        f"image = {quote(image)}",
        f"out_dir = {quote(str((path.parent.parent / name).resolve()))}",
        f"job_prefix = {quote(name)}",
        f"job_group_id = {quote(group_id)}",
        "auto_job_group = false",
        f"common_paths = {quote([str(runtime.resolve())])}",
        f"worker_common_paths = {quote([[str(item.resolve())] for item in partitions])}",
        'backward_files = "worker.log,results/"',
        'max_run_time = "10080"',
    ]
    for partition, count in zip(partitions, task_counts, strict=True):
        lines.extend(("[[task_specs]]", f"name = {quote(partition.stem)}",
                      f"partition_file = {quote(partition.name)}",
                      f"task_count = {count}"))
    path.write_text("\n".join(lines) + "\n")


def prepare(
    out_dir: Path, inventory_dir: Path, source_runtime: Path, *,
    image: str, group_id: str, project_id: str, worker_script: Path,
    workers_per_wave: int = 300,
) -> dict[str, Any]:
    """Write immutable batch requests; no credentials or submission are used."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("submission plan directory must be empty")
    if not 1 <= workers_per_wave <= 300:
        raise ValueError("Bohr workers per wave must be between 1 and 300")
    if not image or not worker_script.is_file():
        raise ValueError("image and image-specific worker script are required")
    inventory_path = inventory_dir / "inventory.json"
    inventory = json.loads(inventory_path.read_text())
    if inventory["schema_version"] != "substrate-qm-bohr-continuation-v1":
        raise ValueError("unsupported continuation inventory")
    smoke_partition = inventory_dir / "smoke-partition.json"
    if protocol._sha256(smoke_partition) != inventory["smoke_partition_sha256"]:
        raise ValueError("smoke partition differs from checked inventory")
    smoke = json.loads(smoke_partition.read_text())
    if len(smoke["tasks"]) != 1 or "gaussian_reuse" not in smoke["tasks"][0]:
        raise ValueError("smoke must reuse one accepted Gaussian result")
    partitions: list[Path] = []
    task_counts: list[int] = []
    for item in inventory["partitions"]:
        partition = inventory_dir / "partitions" / item["file"]
        if protocol._sha256(partition) != item["sha256"]:
            raise ValueError(f"continuation partition changed: {partition}")
        partitions.append(partition)
        task_counts.append(item["task_count"])
    expected = inventory["task_count"] - inventory["states"]["complete"] - \
        inventory["states"]["gaussian_rejected"]
    if sum(task_counts) + 1 != expected:
        raise ValueError("continuation task accounting differs")
    out_dir.mkdir(parents=True, exist_ok=True)
    requests = out_dir / "requests"
    requests.mkdir()
    runtime = out_dir / "runtime.tar.gz"
    bindings = _runtime(source_runtime, runtime, smoke["substrate_qm_sha256"])
    smoke_request = requests / "smoke.toml"
    _request(smoke_request, name="substrate-qm-recovery-smoke",
             partitions=[smoke_partition], task_counts=[1], runtime=runtime,
             worker_script=worker_script, image=image, group_id=group_id,
             project_id=project_id)
    waves: list[dict[str, Any]] = []
    for start in range(0, len(partitions), workers_per_wave):
        number = len(waves)
        name = f"substrate-qm-recovery-wave-{number:03d}"
        path = requests / f"wave-{number:03d}.toml"
        selected = partitions[start:start + workers_per_wave]
        counts = task_counts[start:start + workers_per_wave]
        _request(path, name=name, partitions=selected, task_counts=counts,
                 runtime=runtime, worker_script=worker_script, image=image,
                 group_id=group_id, project_id=project_id)
        waves.append({"number": number, "request": str(path.resolve()),
                      "request_sha256": protocol._sha256(path),
                      "workers": len(selected), "tasks": sum(counts)})
    manifest: dict[str, Any] = {
        "schema_version": "substrate-qm-bohr-submission-plan-v1",
        "inventory_sha256": protocol._sha256(inventory_path),
        "image": image, "job_group_id": group_id,
        "project_id": project_id, "machine_type": "c16_m64_cpu",
        "workers_per_wave": workers_per_wave,
        "smoke_request": str(smoke_request.resolve()),
        "smoke_request_sha256": protocol._sha256(smoke_request),
        "smoke_name": inventory["smoke_name"],
        "waves": waves, **bindings,
    }
    protocol._atomic_json(out_dir / "submission-plan.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("inventory_dir", type=Path)
    parser.add_argument("source_runtime", type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--job-group-id", required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--worker-script", type=Path, required=True)
    parser.add_argument("--workers-per-wave", type=int, default=300)
    args = parser.parse_args()
    print(json.dumps(prepare(
        args.out_dir, args.inventory_dir, args.source_runtime,
        image=args.image, group_id=args.job_group_id, project_id=args.project_id,
        worker_script=args.worker_script, workers_per_wave=args.workers_per_wave,
    ), indent=2))


if __name__ == "__main__":
    main()
