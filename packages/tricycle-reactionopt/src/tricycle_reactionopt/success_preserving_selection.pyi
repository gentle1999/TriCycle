"""Static interface for success-preserving selection."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class SuccessPreservingRequest:
    baseline_dir: str
    candidate_dir: str
    successful_substrates_csv: str
    successful_substrates_sha256: str
    output_dir: str

def _read(path: Path) -> list[dict[str, str]]: ...
def _fingerprint(row: dict[str, str], bits: int) -> Any: ...
def _floor(rows: list[dict[str, str]], bits: int) -> float: ...
def _fingerprint_floor(fps: list[Any]) -> float: ...
def _classified_successes(
    classification: Path,
    baseline_report: dict,
    successes: set[tuple[str, str]],
    bits: int,
) -> dict[str, list[dict]]: ...
def promote_successes(request: SuccessPreservingRequest) -> dict[str, Any]: ...
