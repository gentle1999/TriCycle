# Static interfaces preserve the hash-bound runtime implementation.
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

def _histogram(task: tuple[str, str, int]) -> tuple[str, dict[int, int], int]: ...
def quantile(counts: dict[int, int], probability: float) -> int: ...
def profile(source: Path, output: Path, workers: int = 16) -> dict: ...

@dataclass(frozen=True)
class SizeTruncationRequest:
    classification_dir: str
    output_dir: str
    ene_max_heavy_atoms: int | None = None
    diene_max_heavy_atoms: int | None = None
    workers: int = 16
    quantile_probability: float | None = None

    def __post_init__(self) -> None: ...

def _sizes(task: tuple[str, str, int]) -> tuple[str, list[tuple[int, int]]]: ...
def truncate(request: SizeTruncationRequest) -> dict: ...
def main() -> None: ...
