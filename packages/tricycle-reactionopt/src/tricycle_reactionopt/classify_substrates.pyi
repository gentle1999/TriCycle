# Static interfaces preserve the hash-bound runtime implementation.
from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .substrate_classes import (
    SubstrateClassifier,
)

@dataclass(frozen=True)
class ClassificationRequest:
    pool_dir: str = ""
    output_dir: str = ""
    workers: int = 16
    batch_size: int = 2000
    screening_dir: str = ""

    def __post_init__(self) -> None: ...

def _save(path: Path, value: Any) -> None: ...

_CLASSIFIER: SubstrateClassifier | None = None

def _initialize(rules: dict) -> None: ...
def _batch(role: str, rows: list[dict]) -> list[dict]: ...
def _input_batches(conn: sqlite3.Connection, size: int) -> Iterator[list[dict[str, Any]]]: ...
def _ordered_results(
    executor: ProcessPoolExecutor | None,
    role: str,
    batches: Iterable[list[dict[str, Any]]],
    workers: int,
) -> Iterator[list[dict[str, Any]]]: ...
def classify(request: ClassificationRequest) -> dict: ...
def main() -> None: ...
