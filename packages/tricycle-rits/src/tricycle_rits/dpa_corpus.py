"""Assemble mapped RitS targets from verified DPA optimization outputs.

The route-reuse ledger may include product-backward guesses. Only completed
Gaussian/DPA optimizations, or the separately accepted historical export, are
training targets. All input paths are explicit bindings in the task request.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

from .full_training import _molecules, _xyz_elements


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ","))


def _xyz(reaction: str, text: str) -> None:
    reactants, _products = _molecules(reaction)
    elements = [atom.GetSymbol() for atom in sorted(
        reactants.GetAtoms(), key=lambda atom: atom.GetAtomMapNum()
    )]
    if _xyz_elements(text) != elements:
        raise ValueError("TS XYZ elements disagree with ascending reaction atom maps")


def _normal_termination(path: Path) -> bool:
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 8192))
        return b"Normal termination of Gaussian 16" in stream.read()


def _final_gpu_xyz(path: Path, log: Path) -> tuple[str, int]:
    """Return the final complete Gaussian/DPA optimization frame."""
    lines = path.read_text().splitlines()
    if not lines:
        raise ValueError(f"Empty DPA geometry trajectory: {path}")
    frames: list[str] = []
    energies: list[float] = []
    offset = 0
    symbols: list[str] | None = None
    while offset < len(lines):
        try:
            atoms = int(lines[offset])
        except ValueError as exc:
            raise ValueError(f"Invalid DPA XYZ frame at line {offset + 1}: {path}") from exc
        end = offset + atoms + 2
        if atoms < 1 or end > len(lines):
            raise ValueError(f"Incomplete DPA XYZ frame at line {offset + 1}: {path}")
        frame = "\n".join(lines[offset:end]) + "\n"
        current_symbols = _xyz_elements(frame)
        if symbols is None:
            symbols = current_symbols
        elif symbols != current_symbols:
            raise ValueError(f"DPA XYZ atom order changed between frames: {path}")
        energy = re.fullmatch(r"E\s*=\s*([+-]?\d+(?:\.\d+)?)", lines[offset + 1].strip())
        if energy is None or not math.isfinite(float(energy.group(1))):
            raise ValueError(f"Missing DPA frame energy: {path}")
        energies.append(float(energy.group(1)))
        frames.append(frame)
        offset = end
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 16384))
        tail = stream.read().decode(errors="replace")
    archive_tail = re.sub(r"\n\s+", "", tail)
    archive = re.findall(r"\\HF=([^\\]+)\\RMSD=", archive_tail)
    archive_energy = float(archive[-1]) if archive else None
    if archive_energy is None or abs(archive_energy - energies[-1]) > 1e-5:
        raise ValueError(f"Final DPA frame energy differs from Gaussian archive: {path}")
    return frames[-1], len(frames)


def _downloaded_workers(root: Path, expected: int) -> dict[str, Path]:
    receipts = _rows(root / "download-results.tsv")
    if len(receipts) != expected or any(row["status"] != "DOWNLOADED" for row in receipts):
        raise ValueError(f"DPA download report is incomplete: {root}")
    paths = list(root.glob("worker-*-job-*/*/results/g16-summary.tsv"))
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} DPA worker summaries: {root}")
    return {path.parent.parent.parent.name: path for path in paths}


def _gpu_records(root: Path, workers: int, tasks: int) -> dict[str, dict[str, Any]]:
    summaries = _downloaded_workers(root, workers)
    records: dict[str, dict[str, Any]] = {}
    for summary in summaries.values():
        for row in _rows(summary):
            name = Path(row["gjf"]).name
            if "_ts." not in name or not name.endswith(".gjf"):
                raise ValueError(f"Unexpected DPA task name: {name}")
            reaction_id = name.split("_ts.", 1)[0]
            if reaction_id in records or row["status"] not in {"OK", "FAILED"}:
                raise ValueError(f"Duplicate or invalid DPA result: {reaction_id}")
            stem = name.removesuffix(".gjf")
            worker = summary.parent.parent
            record: dict[str, Any] = {"status": row["status"], "worker": worker,
                                      "gjf": worker / name, "log": worker / (stem + ".log"),
                                      "xyz": worker / (stem + ".ts.xyz")}
            if row["status"] == "OK":
                if row["exit_code"] != "0" or not record["xyz"].is_file() or not record["log"].is_file():
                    raise ValueError(f"Accepted DPA output is missing or has nonzero exit: {reaction_id}")
                if not _normal_termination(record["log"]):
                    raise ValueError(f"Accepted DPA log lacks Gaussian normal termination: {reaction_id}")
            records[reaction_id] = record
    if len(records) != tasks:
        raise ValueError(f"DPA task count differs from expected {tasks}: {len(records)}")
    return records


def _historical_rows(path: Path, wanted: set[int]) -> dict[int, dict[str, str]]:
    result: dict[int, dict[str, str]] = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if index in wanted:
                result[index] = row
    if set(result) != wanted:
        raise ValueError("Historical source rows are missing")
    return result


def prepare(request_path: Path) -> dict[str, Any]:
    request = tomllib.loads(request_path.read_text())
    if request.get("schema") != "tricycle.rits-dpa-corpus-request/v1":
        raise ValueError("Unsupported DPA corpus request")
    source = {name: Path(value) for name, value in request["sources"].items()}
    expected = request["expected"]
    for name, digest in request["sha256"].items():
        if name not in source or not source[name].is_file() or _sha(source[name]) != digest:
            raise ValueError(f"DPA corpus input binding changed: {name}")
    output = Path(request["output"])
    staging = output.with_name(output.name + ".assembling")
    if output.exists() or staging.exists():
        raise ValueError("DPA corpus output or staging already exists")
    ledger_rows = _rows(source["route_task_ledger"])
    routes = {row["reaction_id"]: row for row in _rows(source["routes_csv"])}
    if (len(ledger_rows) != expected["routes"] or len(routes) != len(ledger_rows)
            or len({row["reaction_id"] for row in ledger_rows}) != len(ledger_rows)):
        raise ValueError("Route ledger is incomplete or duplicated")
    old = _gpu_records(source["old_gpu_downloads"], expected["old_workers"], expected["old_tasks"])
    new = _gpu_records(source["new_gpu_downloads"], expected["new_workers"], expected["new_tasks"])
    smoke = _gpu_records(source["smoke_downloads"], expected["smoke_workers"], expected["smoke_tasks"])
    historical_indices = {
        int(row["prior_source_row"]) for row in ledger_rows
        if row["status"] == "accepted_prior_dpa_optimization"
    }
    if len(historical_indices) != expected["historical"]:
        raise ValueError("Historical source rows are duplicated or missing")
    historical = _historical_rows(source["historical_csv_gz"], historical_indices)
    counts: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    frame_counts: Counter[str] = Counter()
    staging.mkdir(parents=True)
    with gzip.open(staging / "mapped-reaction-transition-state.csv.gz", "wt",
                   newline="", encoding="utf-8", compresslevel=6) as export_stream, \
            gzip.open(staging / "source-index.tsv.gz", "wt", newline="",
                      encoding="utf-8", compresslevel=6) as index_stream:
        export = csv.DictWriter(export_stream, fieldnames=["mapped_reaction_smiles", "ts_structure"])
        index = csv.DictWriter(index_stream, fieldnames=[
            "reaction_id", "source", "source_row", "geometry_path", "geometry_sha256",
        ], delimiter="\t")
        export.writeheader()
        index.writeheader()
        for row in ledger_rows:
            reaction_id = row["reaction_id"]
            route = routes[reaction_id]
            reaction = route["mapped_reaction_smiles"]
            if row["status"] == "accepted_prior_dpa_optimization":
                source_row = int(row["prior_source_row"])
                historical_row = historical[source_row]
                if (historical_row["mapped_reaction_smiles"] != reaction or
                        hashlib.sha256(reaction.encode()).hexdigest() != row["prior_mapped_reaction_sha256"]):
                    raise ValueError(f"Historical reaction mapping changed: {reaction_id}")
                xyz = historical_row["ts_structure"]
                source_name = "historical_dpa"
                geometry_path = f"{source['historical_csv_gz']}#row={source_row}"
                source_row_text = str(source_row)
            elif row["status"] == "verified_prior_dpa_geometry":
                result = old.get(reaction_id)
                if result is None:
                    raise ValueError(f"Prior GPU task is missing: {reaction_id}")
                if result["status"] != "OK":
                    failures["prior_gpu_failed"] += 1
                    continue
                xyz, frames = _final_gpu_xyz(result["xyz"], result["log"])
                source_name = "prior_gpu_dpa"
                frame_counts[source_name] += frames
                geometry_path = str(result["xyz"])
                source_row_text = ""
            elif row["status"] == "pending_dpa_optimization":
                result = new.get(reaction_id) or smoke.get(reaction_id)
                if result is None:
                    failures["no_valid_initial_guess"] += 1
                    continue
                if result["status"] != "OK":
                    failures["current_gpu_failed"] += 1
                    continue
                xyz, frames = _final_gpu_xyz(result["xyz"], result["log"])
                source_name = "current_gpu_dpa" if reaction_id in new else "current_gpu_smoke"
                frame_counts[source_name] += frames
                geometry_path = str(result["xyz"])
                source_row_text = ""
            else:
                raise ValueError(f"Unexpected route decision: {row['status']}")
            _xyz(reaction, xyz)
            export.writerow({"mapped_reaction_smiles": reaction, "ts_structure": xyz})
            index.writerow({"reaction_id": reaction_id, "source": source_name,
                            "source_row": source_row_text, "geometry_path": geometry_path,
                            "geometry_sha256": hashlib.sha256(xyz.encode()).hexdigest()})
            counts[source_name] += 1
    if (sum(counts.values()) != expected["training_rows"] or
            dict(failures) != expected["failures"] or
            counts["historical_dpa"] != expected["historical"]):
        raise ValueError(f"DPA corpus counts differ: accepted={dict(counts)} failed={dict(failures)}")
    manifest = {
        "schema": "tricycle.rits-dpa-corpus/v1", "status": "verified",
        "routes": len(ledger_rows), "training_rows": sum(counts.values()),
        "rows_by_source": dict(counts), "excluded_by_reason": dict(failures),
        "trajectory_frames_by_source": dict(frame_counts),
        "selection": "one verified DPA-optimized TS structure per route; historical source retained",
        "scope": "approximate DPA TS for RitS cold-start training; no unique imaginary-frequency test",
        "request_sha256": _sha(request_path),
        "input_sha256": {name: _sha(path) for name, path in source.items() if path.is_file()},
        "files_sha256": {p.name: _sha(p) for p in staging.iterdir() if p.is_file()},
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    staging.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.request), indent=2))


if __name__ == "__main__":
    main()
