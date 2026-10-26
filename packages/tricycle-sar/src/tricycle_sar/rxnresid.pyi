"""Static interface for the accompanying runtime implementation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

def sampling_training_recipe(overrides: Mapping[str, Any] | None = ...) -> dict[str, Any]: ...
def load_base_config(source_directory: Path) -> dict[str, Any]: ...
def write_round_config(
    path: Path,
    base_config: Mapping[str, Any],
    *,
    training_csv: Path,
    split_manifest: Path,
    output_dir: Path,
    epochs: int,
    batch_size_paths: int,
    device: str,
    mixed_precision: str,
    seed: int,
    hyperparameters: Mapping[str, Any] | None = ...,
) -> None: ...
def write_all_train_manifest(training_csv: Path, manifest_path: Path) -> int: ...
def prepare_refit_checkpoint(
    previous_checkpoint: Path,
    refit_checkpoint: Path,
    *,
    training_csv: Path,
    split_manifest: Path,
    fixed_seed: int,
) -> None: ...
def fit_all_revealed(
    data: Path,
    out: Path,
    recipe: Mapping[str, Any],
    *,
    source: Path,
    previous: Path | None = ...,
) -> Path: ...
