"""Extract CPU-only accounting evidence from hash-verified Gaussian artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol

from tricycle_core.io import file_sha256

from .models import ReactionFilterRequest

_TIME = re.compile(
    rb"(Job cpu time|Elapsed time):[ \t]*([0-9]+) days[ \t]*"
    rb"([0-9]+) hours[ \t]*([0-9]+) minutes[ \t]*([0-9]+(?:\.[0-9]*)?) seconds\.?[ \t]*\r?$",
    re.MULTILINE,
)
_TERMINATION = re.compile(rb"(?:Normal termination of Gaussian|Error termination via Lnk1e)[^\r\n]*")
_START = re.compile(rb"Entering Gaussian System")


class ArtifactContentReader(Protocol):
    def download_artifact_bytes(self, *, project_id: str, artifact_id: str, size_bytes: int) -> bytes: ...
    def download_artifact_batch_bytes(self, *, project_id: str, artifacts: Mapping[str, int]) -> dict[str, bytes]: ...


class ArtifactCostAdapter(ArtifactContentReader, Protocol):
    def export_artifact_catalog(
        self, request: ReactionFilterRequest, destination: Path,
    ) -> Any: ...


def gaussian_cpu_time(content: bytes) -> dict[str, Any]:
    """Sum job CPU footers, including error terminations; never add elapsed time.

    A missing footer or a trailing unfinished job leaves the total unknown.
    Completed-job CPU values remain available as a lower bound in such files.
    """
    def line_matches(pattern: re.Pattern[bytes], markers: tuple[bytes, ...]) -> list[re.Match[bytes]]:
        # Search literal markers before parsing a handful of footer lines;
        # large numerical blocks need no regular-expression processing.
        found: list[re.Match[bytes]] = []
        for marker in markers:
            offset = content.find(marker)
            while offset != -1:
                if not content[content.rfind(b"\n", 0, offset) + 1:offset].strip(b" \t"):
                    match = pattern.match(content, offset)
                    if match is not None:
                        found.append(match)
                offset = content.find(marker, offset + len(marker))
        return sorted(found, key=lambda match: match.start())

    matches = line_matches(_TIME, (b"Job cpu time:", b"Elapsed time:"))
    cpu = [m for m in matches if m[1] == b"Job cpu time"]
    elapsed = [m for m in matches if m[1] == b"Elapsed time"]
    ends = line_matches(_TERMINATION, (b"Normal termination", b"Error termination"))

    def seconds(items: list[re.Match[bytes]]) -> float:
        return math.fsum(int(m[2]) * 86400 + int(m[3]) * 3600 + int(m[4]) * 60 + float(m[5])
                         for m in items)

    complete = bool(cpu) and len(cpu) == len(ends)
    previous = 0
    for footer, end in zip(cpu, ends, strict=False):
        # Gaussian prints CPU time before normal termination, but AFTER the
        # actual error termination. "Error termination request processed" is
        # an intermediate diagnostic, not a second terminated job.
        first, last = min(footer.start(), end.start()), max(footer.end(), end.end())
        complete = complete and first >= previous
        previous = last
    if complete:
        complete = not _START.search(content[previous:])
    complete = complete and len(list(_START.finditer(content))) <= len(ends)
    known = seconds(cpu)
    return {
        "cpu_time_seconds": known if complete else None,
        "known_cpu_time_seconds": known,
        "elapsed_time_seconds": seconds(elapsed) if complete and len(elapsed) == len(cpu) else None,
        "cpu_timing_status": "complete" if complete else "missing-complete-cpu-footer",
        "cpu_footer_count": len(cpu), "termination_count": len(ends),
        "timing_lines": [content[content.rfind(b"\n", 0, m.start()) + 1:m.end()].decode("ascii") for m in matches],
        "cpu_time_policy": "gaussian-job-cpu-only-v1",
    }


def original_log_cpu_time(content: bytes) -> dict[str, Any]:
    if re.search(rb"O[ \t]+R[ \t]+C[ \t]+A", content[:4096]):
        # ORCA's TOTAL RUN TIME does not establish actual aggregate CPU use.
        # Do not infer CPU seconds by multiplying a runtime by requested cores.
        return {"cpu_time_seconds": None, "known_cpu_time_seconds": 0,
                "cpu_timing_status": "cpu-time-not-reported", "source_format": "orca",
                "cpu_time_policy": "gaussian-job-cpu-only-v1"}
    return gaussian_cpu_time(content)


class LocalArtifactIndex:
    """Resolve local source candidates by name, then prove identity by SHA-256."""

    def __init__(self, roots: list[Path]) -> None:
        self.paths: dict[tuple[str, int], list[Path]] = defaultdict(list)
        for root in roots:
            if not root.is_dir():
                raise ValueError(f"artifact source root is not a directory: {root}")
            for directory, _folders, files in os.walk(root):
                for name in files:
                    if name.casefold().endswith((".log", ".out")):
                        path = Path(directory) / name
                        self.paths[name, path.stat().st_size].append(path)

    def read(self, item: dict[str, Any]) -> tuple[bytes, str] | None:
        for path in self.paths.get((item["original_filename"], item["size_bytes"]), []):
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() == item["content_sha256"]:
                return content, str(path.resolve())
        return None


def export_cpu_evidence(
    folder: Path, *, project_id: str, adapter: ArtifactContentReader,
    sources: LocalArtifactIndex, workers: int = 4,
) -> dict[str, Any]:
    """Write resumable per-file CPU evidence, retaining explicit unavailable files."""
    catalog = folder / "artifact-catalog.jsonl"
    receipt = json.loads(catalog.with_suffix(".receipt.json").read_text())
    if receipt.get("project_id") != project_id or receipt.get("sha256") != file_sha256(catalog):
        raise ValueError("CPU extraction catalog does not match its receipt")
    items = [json.loads(line) for line in catalog.read_text().splitlines()]
    items = [item for item in items if item["artifact_kind"] == "calculation_output"]
    if any(item["project_id"] != project_id for item in items):
        raise ValueError("CPU extraction catalog contains another project")
    path = folder / "artifact-cpu-times.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            existing[row["id"]] = row
    for item in items:
        old = existing.get(item["id"])
        if old and (old["project_id"] != project_id or old["content_sha256"] != item["content_sha256"]):
            raise ValueError("CPU extraction resume evidence does not match the catalog")

    def identity(item: dict[str, Any]) -> dict[str, Any]:
        return {"id": item["id"], "project_id": project_id,
                "content_sha256": item["content_sha256"], "size_bytes": item["size_bytes"]}

    def parsed(item: dict[str, Any], content: bytes, origin: str) -> dict[str, Any]:
        if len(content) != item["size_bytes"] or hashlib.sha256(content).hexdigest() != item["content_sha256"]:
            raise ValueError(f"artifact content failed integrity validation: {item['id']}")
        return {**identity(item), **original_log_cpu_time(content), "source": origin}

    def unavailable(item: dict[str, Any], exc: Exception) -> dict[str, Any]:
        return {**identity(item), "cpu_time_seconds": None, "known_cpu_time_seconds": 0,
                "cpu_timing_status": "source-unavailable", "error": str(exc)}

    def extract(item: dict[str, Any]) -> dict[str, Any]:
        try:
            local = sources.read(item)
            if local is not None:
                content, origin = local
            else:
                content = adapter.download_artifact_bytes(
                    project_id=project_id, artifact_id=item["id"], size_bytes=item["size_bytes"],
                )
                origin = "database-artifact-download"
        except Exception as exc:
            return unavailable(item, exc)
        return parsed(item, content, origin)

    def extract_unit(unit: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(unit) == 1:
            return [extract(unit[0])]
        try:
            contents = adapter.download_artifact_batch_bytes(
                project_id=project_id, artifacts={item["id"]: item["size_bytes"] for item in unit},
            )
        except Exception as exc:
            return [unavailable(item, exc) for item in unit]
        return [parsed(item, contents[item["id"]], "database-artifact-download") for item in unit]

    retry_ids = {ident for ident, row in existing.items() if row.get("cpu_time_seconds") is None}
    if retry_ids:
        attempt = 1
        while (folder / f"artifact-cpu-times.attempt-{attempt}.jsonl").exists():
            attempt += 1
        archive = folder / f"artifact-cpu-times.attempt-{attempt}.jsonl"
        path.replace(archive)
        if path.with_suffix(".receipt.json").exists():
            path.with_suffix(".receipt.json").replace(archive.with_suffix(".receipt.json"))
        existing = {ident: row for ident, row in existing.items() if ident not in retry_ids}
        with path.open("w", encoding="utf-8") as handle:
            for row in existing.values():
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending = [item for item in items if item["id"] not in existing]
    units: list[list[dict[str, Any]]] = []
    remote: list[dict[str, Any]] = []
    remote_bytes = 0
    for item in pending:
        if (item["original_filename"], item["size_bytes"]) in sources.paths:
            units.append([item])
            continue
        if remote and (len(remote) == 32 or remote_bytes + item["size_bytes"] > 32 * 1024 * 1024):
            units.append(remote)
            remote, remote_bytes = [], 0
        remote.append(item)
        remote_bytes += item["size_bytes"]
    if remote:
        units.append(remote)
    with path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as executor:
        index = 0
        checkpoint = 500
        for future in as_completed([executor.submit(extract_unit, unit) for unit in units]):
            for row in future.result():
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                existing[row["id"]] = row
                index += 1
            handle.flush()
            if index >= checkpoint:
                print(f"CPU evidence {folder.name}: {index}/{len(pending)} new files", flush=True)
                checkpoint = (index // 500 + 1) * 500
    result = {"project_id": project_id, "source_catalog_sha256": file_sha256(catalog),
              "sha256": file_sha256(path), "file_count": len(items),
              "complete_file_count": sum(existing[item["id"]]["cpu_time_seconds"] is not None for item in items),
              "policy": "gaussian-job-cpu-only-v1", "timing_unit": "cpu_seconds",
              "previous_attempts": {p.name: file_sha256(p) for p in sorted(folder.glob("artifact-cpu-times.attempt-*.jsonl"))}}
    path.with_suffix(".receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
