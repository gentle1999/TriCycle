"""Streaming input and audited output for local ZINC substrate screening."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tricycle_core.errors import InvalidRequestError
from tricycle_core.toml import dump_toml

from .screening_rules import ScreeningRules, SubstrateScreener


@dataclass(frozen=True)
class SubstrateScreeningRequest:
    source_dir: str
    output_dir: str | None = None
    input_glob: str = "*/*.smi"
    max_records: int | None = None
    workers: int = 1
    rules: ScreeningRules = field(default_factory=ScreeningRules)
    reference_notebook: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.source_dir, str) or not self.source_dir.strip():
            raise InvalidRequestError("source_dir is required")
        if self.output_dir is not None and (
            not isinstance(self.output_dir, str) or not self.output_dir.strip()
        ):
            raise InvalidRequestError("output_dir must be a nonempty path")
        if (
            not isinstance(self.input_glob, str)
            or not self.input_glob
            or Path(self.input_glob).is_absolute()
            or ".." in Path(self.input_glob).parts
        ):
            raise InvalidRequestError("input_glob must stay within source_dir")
        if self.max_records is not None and (
            type(self.max_records) is not int or self.max_records < 1
        ):
            raise InvalidRequestError("max_records must be a positive integer or omitted")
        if not isinstance(self.rules, ScreeningRules):
            raise InvalidRequestError("rules must be ScreeningRules")
        if type(self.workers) is not int or not 1 <= self.workers <= 64:
            raise InvalidRequestError("workers must be an integer from 1 to 64")
        if self.workers > 1 and self.max_records is not None:
            raise InvalidRequestError("max_records requires workers=1")
        if not isinstance(self.reference_notebook, str):
            raise InvalidRequestError("reference_notebook must be a string")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> SubstrateScreeningRequest:
        allowed = {
            "source_dir",
            "output_dir",
            "input_glob",
            "max_records",
            "workers",
            "rules",
            "reference_notebook",
        }
        if unknown := set(payload) - allowed:
            raise InvalidRequestError(f"unknown screen-substrates fields: {sorted(unknown)}")
        values = dict(payload)
        rules = values.pop("rules", {})
        if not isinstance(rules, Mapping):
            raise InvalidRequestError("rules must be a TOML table")
        if "source_dir" not in values:
            raise InvalidRequestError("source_dir is required")
        return cls(**values, rules=ScreeningRules.from_mapping(rules))

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "source_dir": self.source_dir,
            "input_glob": self.input_glob,
            "rules": self.rules.to_dict(),
            "workers": self.workers,
            "reference_notebook": self.reference_notebook,
        }
        for name in ("output_dir", "max_records"):
            if (value := getattr(self, name)) is not None:
                result[name] = value
        return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def screen_substrates(
    request: SubstrateScreeningRequest,
    *,
    workdir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Dispatch strict screening with deterministic source-file ordering."""
    if request.workers > 1:
        from .screening_parallel import screen_parallel

        return screen_parallel(request, workdir=workdir, output_dir=output_dir)
    return _screen_substrates_serial(request, workdir=workdir, output_dir=output_dir)


def _screen_substrates_serial(
    request: SubstrateScreeningRequest,
    *,
    workdir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Write every accepted source record and first-failure counts.

    Input is the mounted filesystem supplied by the caller. This function is
    execution only; planning never enumerates or opens mounted input files.
    A fresh output subdirectory prevents accidental replacement of evidence.
    """
    from rdkit import rdBase

    source = Path(request.source_dir)
    source = (workdir / source).resolve() if not source.is_absolute() else source.resolve()
    if not source.is_dir():
        raise InvalidRequestError(f"source_dir does not exist: {source}")
    files = sorted(path for path in source.glob(request.input_glob) if path.is_file())
    if not files:
        raise InvalidRequestError(f"no input files match {source / request.input_glob}")
    if any(not path.resolve().is_relative_to(source) for path in files):
        raise InvalidRequestError("input symlinks must stay within source_dir")
    destination = output_dir / "screening"
    destination.mkdir(parents=True, exist_ok=False)
    dump_toml(destination / "request.toml", request.to_dict())
    rules_hash = hashlib.sha256(
        json.dumps(request.rules.to_dict(), sort_keys=True).encode()
    ).hexdigest()
    counts: dict[str, Counter[str]] = {"ene": Counter(), "diene": Counter()}
    summary: dict[str, Any] = {
        "schema_version": "tricycle.reactionopt/substrate-screening-v1",
        "status": "running",
        "complete": False,
        "source_dir": str(source),
        "input_glob": request.input_glob,
        "input_files_discovered": len(files),
        "input_files_processed": 0,
        "records_processed": 0,
        "rules_sha256": rules_hash,
        "rdkit_version": rdBase.rdkitVersion,
        "implementation_sha256": {
            path.name: _sha256(path)
            for path in (Path(__file__), Path(__file__).with_name("screening_rules.py"))
        },
        "rules": request.rules.to_dict(),
    }
    dump_toml(destination / "summary.toml", summary)
    screener = SubstrateScreener(request.rules)
    columns = [
        "zinc_id",
        "smiles",
        "canonical_smiles",
        "structure_id",
        "source_file",
        "source_line",
        "ene_site_count",
        "diene_site_count",
    ]
    total = 0
    limited = False
    try:
        with (
            (destination / "ene.csv").open("w", newline="", encoding="utf-8") as ene_file,
            (destination / "diene.csv").open("w", newline="", encoding="utf-8") as diene_file,
            (destination / "inputs.csv").open("w", newline="", encoding="utf-8") as input_file,
        ):
            writers = {
                "ene": csv.DictWriter(ene_file, fieldnames=columns),
                "diene": csv.DictWriter(diene_file, fieldnames=columns),
            }
            for writer in writers.values():
                writer.writeheader()
            inventory = csv.DictWriter(
                input_file,
                fieldnames=["path", "bytes_read", "sha256", "fully_read", "records"],
            )
            inventory.writeheader()
            for path in files:
                digest = hashlib.sha256()
                bytes_read = 0
                records = 0
                relative = str(path.relative_to(source))
                summary["current_source_file"] = relative
                with path.open("rb") as handle:
                    header = handle.readline()
                    digest.update(header)
                    bytes_read += len(header)
                    if header.decode("utf-8-sig").split() != ["smiles", "zinc_id"]:
                        raise InvalidRequestError(f"expected 'smiles zinc_id' header in {path}")
                    for line_number, raw in enumerate(handle, start=2):
                        if request.max_records is not None and total >= request.max_records:
                            limited = True
                            break
                        digest.update(raw)
                        bytes_read += len(raw)
                        if not raw.strip():
                            continue
                        summary["current_source_line"] = line_number
                        fields = raw.decode("utf-8").split()
                        if len(fields) != 2:
                            raise InvalidRequestError(
                                f"expected two fields at {path}:{line_number}"
                            )
                        smiles, zinc_id = fields
                        decision = screener.evaluate(smiles)
                        total += 1
                        records += 1
                        row = {
                            "zinc_id": zinc_id,
                            "smiles": smiles,
                            "canonical_smiles": decision.canonical_smiles,
                            "structure_id": hashlib.sha256(
                                decision.canonical_smiles.encode()
                            ).hexdigest(),
                            "source_file": relative,
                            "source_line": line_number,
                            "ene_site_count": decision.ene_site_count,
                            "diene_site_count": decision.diene_site_count,
                        }
                        for role in ("ene", "diene"):
                            reason = getattr(decision, f"{role}_reason")
                            counts[role][reason] += 1
                            if reason == "accepted":
                                writers[role].writerow(row)
                inventory.writerow(
                    {
                        "path": relative,
                        "bytes_read": bytes_read,
                        "sha256": digest.hexdigest(),
                        "fully_read": not limited,
                        "records": records,
                    }
                )
                inventory_file_count = summary["input_files_processed"] + 1
                summary.update(
                    input_files_processed=inventory_file_count,
                    records_processed=total,
                    counts={role: dict(counter) for role, counter in counts.items()},
                )
                dump_toml(destination / "summary.toml", summary)
                if limited:
                    break
        summary.update(
            status="partial" if limited else "succeeded",
            complete=not limited,
            output_sha256={
                name: _sha256(destination / name) for name in ("ene.csv", "diene.csv", "inputs.csv")
            },
        )
    except BaseException as error:
        summary.update(
            status="failed",
            complete=False,
            records_processed=total,
            counts={role: dict(counter) for role, counter in counts.items()},
            error_type=type(error).__name__,
            error=str(error),
        )
        dump_toml(destination / "summary.toml", summary)
        raise
    dump_toml(destination / "summary.toml", summary)
    return {**summary, "output_dir": str(destination)}
