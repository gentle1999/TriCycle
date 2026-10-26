"""Shared native RxnResid data and checkpoint adapters.

The caller supplies its task's data/splits and frozen training recipe. Unspecified
model settings remain those of the pinned upstream source.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def sampling_training_recipe(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve new sampling tasks only; workers consume their frozen recipe."""
    import math
    import tomllib

    recipe = tomllib.loads(
        (Path(__file__).parent / "assets/rxnresid-sampling-training.toml").read_text()
    )
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ValueError("Sampling training must be a mapping")
    values = dict(overrides or {})
    if set(values) - recipe.keys():
        raise ValueError("Unknown sampling training field")
    recipe.update(values)
    for key in ("epochs", "batch_size_paths"):
        if type(recipe[key]) is not int or recipe[key] < 1:
            raise ValueError(f"Invalid sampling training {key}")
    parameters = recipe["hyperparameters"]
    allowed = {"loss_evidential", "learning_rate", "component_learning_rate", "patience"}
    if not isinstance(parameters, dict) or set(parameters) - allowed:
        raise ValueError("Unsupported sampling hyperparameters; native refit schedule is fixed")
    for key, value in parameters.items():
        if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                or (key != "loss_evidential" and value == 0)
                or (key == "patience" and type(value) is not int)):
            raise ValueError(f"Invalid sampling hyperparameter: {key}")
    return copy.deepcopy(recipe)


def load_base_config(source_directory: Path) -> dict[str, Any]:
    try:
        import yaml  # pyright: ignore[reportMissingImports, reportMissingModuleSource]  # isort: skip
    except ImportError as exc:
        raise RuntimeError("PyYAML is required by the RxnResid worker image") from exc
    config_path = source_directory / "configs" / "rxnresid.yaml"
    if not config_path.is_file():
        raise ValueError(f"RxnResid base config not found: {config_path}")
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"RxnResid config is not a mapping: {config_path}")
    return value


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
    hyperparameters: Mapping[str, Any] | None = None,
) -> None:
    import yaml  # pyright: ignore[reportMissingImports, reportMissingModuleSource]  # isort: skip

    config = copy.deepcopy(dict(base_config))
    if hyperparameters:
        from tricycle_sar.backends.complete_runner import rxnresid_hyperparameters

        config, refit_arguments = rxnresid_hyperparameters(config, dict(hyperparameters))
        if refit_arguments:
            raise ValueError("Sampling preserves the native checkpoint refit schedule")
    data = config.setdefault("data", {})
    training = config.setdefault("training", {})
    if not isinstance(data, dict) or not isinstance(training, dict):
        raise ValueError("RxnResid base config data/training sections must be mappings")
    data["path"] = str(training_csv)
    data["split_manifest"] = str(split_manifest)
    data["cache_enabled"] = False
    data["cache_dir"] = str(output_dir / "dataset-cache")
    data["target_column"] = "G_T_activate"
    data["reaction_column"] = "rxn_smiles"
    data["path_id_column"] = "path_id"
    data["include_stereo"] = True
    data["baseline_reduction"] = "mean"
    data["component_id_columns"] = ["ene_id", "diene_id"]
    training["epochs"] = epochs
    training["batch_size_paths"] = batch_size_paths
    training["device"] = device
    training["mixed_precision"] = mixed_precision
    training["seed"] = seed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def write_all_train_manifest(training_csv: Path, manifest_path: Path) -> int:
    from rxnresid.data.dataset import ReactionGroupDataset  # pyright: ignore[reportMissingImports, reportMissingModuleSource]  # isort: skip
    from rxnresid.data.split import (
        FoldAssignment,
        SplitManifest,
        dataset_group_fingerprint,
        dataset_record_fingerprint,
        save_split_manifest,
    )  # pyright: ignore[reportMissingImports, reportMissingModuleSource]  # isort: skip

    dataset = ReactionGroupDataset(
        training_csv,
        target_column="G_T_activate",
        reaction_column="rxn_smiles",
        path_id_column="path_id",
        include_stereo=True,
        baseline_reduction="mean",
        cache_dir=None,
    )
    manifest = SplitManifest(
        schema_version=1,
        strategy="active_learning_all_selected_train",
        seed=0,
        num_folds=1,
        dataset_group_count=len(dataset),
        dataset_fingerprint=dataset_group_fingerprint(dataset),
        dataset_row_count=len(dataset.rows),
        dataset_record_fingerprint=dataset_record_fingerprint(dataset),
        folds=(
            FoldAssignment(
                fold_index=0,
                train_group_ids=tuple(dataset.group_ids),
                valid_group_ids=(),
                test_group_ids=(),
            ),
        ),
    )
    save_split_manifest(manifest, manifest_path)
    return len(dataset.rows)


def prepare_refit_checkpoint(
    previous_checkpoint: Path,
    refit_checkpoint: Path,
    *,
    training_csv: Path,
    split_manifest: Path,
    fixed_seed: int,
) -> None:
    """Point a copy of the previous weights at the current cumulative dataset."""

    import torch  # pyright: ignore[reportMissingImports, reportMissingModuleSource]  # isort: skip

    checkpoint = torch.load(
        previous_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError(f"invalid RxnResid checkpoint: {previous_checkpoint}")
    raw_config = checkpoint.get("config")
    if not isinstance(raw_config, Mapping):
        raise ValueError(f"checkpoint has no project config: {previous_checkpoint}")
    config = copy.deepcopy(dict(raw_config))
    raw_data = config.setdefault("data", {})
    if not isinstance(raw_data, dict):
        raise ValueError(f"checkpoint data config is invalid: {previous_checkpoint}")
    raw_data["path"] = str(training_csv.resolve())
    raw_data["split_manifest"] = str(split_manifest.resolve())
    raw_data["cache_enabled"] = False
    checkpoint["config"] = config

    # Refit recomputes normalization statistics for the expanded labeled pool.
    checkpoint["target_statistics"] = None
    raw_resolved = checkpoint.get("resolved_run")
    if isinstance(raw_resolved, Mapping):
        resolved = copy.deepcopy(dict(raw_resolved))
        resolved["seed"] = fixed_seed
        checkpoint["resolved_run"] = resolved

    refit_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, refit_checkpoint)


def fit_all_revealed(
    data: Path,
    out: Path,
    recipe: Mapping[str, Any],
    *,
    source: Path,
    previous: Path | None = None,
) -> Path:
    """Train/refit cumulative native labels with the shared backend and config contract."""
    import subprocess

    from tricycle_sar.backends import get_backend

    out.mkdir(parents=True, exist_ok=True)
    split = out / "split.json"
    write_all_train_manifest(data, split)
    config = out / "config.yaml"
    write_round_config(
        config,
        load_base_config(source),
        training_csv=data,
        split_manifest=split,
        output_dir=out,
        epochs=recipe["epochs"],
        batch_size_paths=recipe["batch_size_paths"],
        device=recipe["device"],
        mixed_precision=recipe.get("mixed_precision", "no"),
        seed=recipe.get("seed", 42),
        hyperparameters=recipe.get("hyperparameters"),
    )
    backend = get_backend("rxnresid")
    options = {
        "python_executable": sys.executable,
        "source_directory": source,
        "output": str(out / "model"),
        "epochs": recipe["epochs"],
        "batch_size": recipe["batch_size_paths"],
        "device": recipe["device"],
        "mixed_precision": recipe.get("mixed_precision", "no"),
    }
    if previous:
        refit = out / "refit-input.pt"
        prepare_refit_checkpoint(
            previous,
            refit,
            training_csv=data,
            split_manifest=split,
            fixed_seed=recipe.get("seed", 42),
        )
        command = backend.refit_command(checkpoint=str(refit), **options)
    else:
        command = backend.training_command(
            config=str(config), fold_index=0, seed=recipe.get("seed", 42), **options
        )
    with (out / "train.log").open("w") as log:
        subprocess.run(command, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
    checkpoint = out / "model/checkpoint.pt"
    if not checkpoint.is_file():
        raise ValueError("SAR training produced no checkpoint")
    return checkpoint
