"""Prepare bounded DPA input batches from a verified product-backward handoff.

Operational composition of package APIs only; no remote submission or chemistry
algorithm is implemented here. Existing completed preparations are verified when
resuming; an interrupted nonempty preparation is preserved and fails explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

from tricycle_bohrsubmit.models import DpaBernyRequest
from tricycle_bohrsubmit.staging import stage_dpa_berny
from tricycle_reactionopt.product_backward_batch import verify_handoff


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(handoff: Path, request: Path, output: Path, workdir: Path,
            chunk_size: int, allow_partial: bool, routes_csv: Path | None = None) -> dict:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    selected = verify_handoff(handoff, allow_partial=allow_partial, routes_csv=routes_csv)
    if not selected:
        raise ValueError("No valid selected TS geometry to prepare")
    config = DpaBernyRequest.from_mapping(tomllib.loads(request.read_text()))
    if config.engine != "dpa" or config.task_type != "ts":
        raise ValueError("Expected the bound DPA TS optimization protocol")
    assert config.model_path is not None
    binding = {"handoff_manifest_sha256": digest(handoff / "manifest.json"),
               "request_sha256": digest(request), "model_sha256": digest(config.model_path),
               "chunk_size": chunk_size, "allow_partial": allow_partial}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        if prior["binding"] != binding:
            raise ValueError("DPA preparation bindings changed")
    state: dict[str, Any] = {"status": "preparing", "binding": binding, "selected_routes": len(selected),
             "optimization_submitted": False, "batches": []}

    def save() -> None:
        temporary = output / "manifest.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(manifest)

    save()
    try:
        for start in range(0, len(selected), chunk_size):
            index = start // chunk_size
            records = selected[start:start + chunk_size]
            folder = output / f"batch-{index:04d}"
            receipt = output / f"batch-{index:04d}.json"
            route_ids = [r["reaction_id"] for r in records]
            if receipt.exists():
                prepared = json.loads(receipt.read_text())
                if prepared["reaction_ids"] != route_ids:
                    raise ValueError("Prepared route identities changed")
                for name, checksum in prepared["files"].items():
                    if digest(folder / name) != checksum:
                        raise ValueError("Prepared DPA records changed")
            else:
                job_prefix = f"{config.job_prefix or 'product-backward'}-{index:04d}"
                current = replace(config, xyz_patterns=tuple(r["xyz"] for r in records),
                                  workers=min(config.workers, len(records)), out_dir=folder,
                                  job_prefix=job_prefix)
                staged = stage_dpa_berny(current, run_id=job_prefix,
                                         workdir=workdir, dry_run=True)
                assert staged.task_count == len(records)
                prepared = {"batch": index, "tasks": staged.task_count, "workers": staged.workers,
                            "reaction_ids": route_ids, "directory": str(folder.resolve()),
                            "files": {str(p.relative_to(folder)): digest(p)
                                      for p in folder.rglob("*") if p.is_file()}}
                receipt.write_text(json.dumps(prepared, indent=2) + "\n")
            state["batches"].append({k: prepared[k] for k in ("batch", "tasks", "workers", "directory")})
            save()
            print(f"Prepared {start+len(records)}/{len(selected)} DPA TS inputs", flush=True)
        state["status"] = "prepared"
        save()
        return state
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--routes-csv", type=Path,
                        help="Relocated route ledger; its original checksum must match")
    args = parser.parse_args()
    print(json.dumps(prepare(args.handoff, args.request, args.output, args.workdir,
                             args.chunk_size, args.allow_partial, args.routes_csv), indent=2))


if __name__ == "__main__":
    main()
