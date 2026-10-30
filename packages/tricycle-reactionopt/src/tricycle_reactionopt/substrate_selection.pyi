# Static interfaces preserve the hash-bound runtime implementation.
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

@dataclass(frozen=True)
class SubstrateSelectionRequest:
    screening_dir: str
    output_dir: str
    ene_count: int = 2000
    diene_count: int = 5000
    random_seed: int = 42
    fingerprint_bits: int = 2048
    fingerprint_threads: int = 16
    fingerprint_chirality: bool = True
    n_init: int = 3
    max_iter: int = 100

    def __post_init__(self) -> None: ...

def _save(path: Path, value: Any) -> None: ...
def connectivity(smiles: str) -> str: ...
def stereoisomer_identity(smiles: str) -> str: ...
def _pool(source: Path, output: Path, role: str) -> tuple[sqlite3.Connection, int]: ...
def _fingerprints(conn: sqlite3.Connection, bits: int, threads: int, *, chirality: bool) -> Any: ...
def cluster_representatives(
    matrix: Any, count: int, *, seed: int, n_init: int, max_iter: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...
def _select(request: SubstrateSelectionRequest) -> dict[str, Any]: ...
def select(request: SubstrateSelectionRequest) -> dict[str, Any]: ...
def main() -> None: ...
