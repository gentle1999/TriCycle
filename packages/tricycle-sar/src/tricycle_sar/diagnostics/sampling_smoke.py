"""Compare native sampling train/refit recipes on revealed proxy labels only."""

from __future__ import annotations

import argparse
import csv
import json
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

from tricycle_core.io import file_sha256, write_json
from tricycle_core.metrics import regression_metrics
from tricycle_core.toml import load_toml

from tricycle_sar import get_backend
from tricycle_sar.backends.complete_runner import rxnresid_hyperparameters
from tricycle_sar.predictions import validate_rows
from tricycle_sar.rxnresid import (
    fit_all_revealed,
    load_base_config,
    write_all_train_manifest,
    write_round_config,
)
from tricycle_sar.sampling_runtime import verify


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pair(row: dict) -> tuple[str, str]:
    return str(row["ene_id"]).zfill(12), str(row["diene_id"]).zfill(12)


def validate_partitions(root: Path) -> None:
    initial, expanded, monitor = (rows(root / name) for name in (
        "initial.csv", "expanded.csv", "monitor.csv"))
    a, b, m = ({pair(r) for r in table} for table in (initial, expanded, monitor))
    if not a or not m or not a < b or (a | b) & m:
        raise ValueError("Require nested training pairs and disjoint revealed monitor pairs")
    old = {r["path_id"]: r for r in initial}
    new = {r["path_id"]: r for r in expanded}
    if any(new.get(key) != value for key, value in old.items()):
        raise ValueError("Expanded data changed previously revealed labels")


def monitor_metrics(predictions: list[dict], expected: list[dict]) -> dict:
    """Validate native float32 target transport; score against original source labels."""
    validate_rows(predictions, expected=expected, required=("prediction", "target"))
    targets = {r["path_id"]: float(r["G_T_activate"]) for r in expected}
    for row in predictions:
        original = targets[row["path_id"]]
        transported = struct.unpack("f", struct.pack("f", original))[0]
        if float(row["target"]) != transported:
            raise ValueError("Reported targets differ from float32-encoded frozen DPA labels")
    return regression_metrics([targets[r["path_id"]] for r in predictions],
                              [float(r["prediction"]) for r in predictions])


class GpuMonitor:
    """Sample device memory, including CUDA allocations outside the training process."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.samples: list[float] = []
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.is_set():
            try:
                value = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True)
                self.samples.extend(float(v) for v in value.stdout.splitlines())
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(2)

    def finish(self) -> dict:
        self.stop.set()
        self.thread.join(timeout=6)
        return {"sampled_device_memory_peak_mib": max(self.samples) if self.samples else None,
                "memory_samples": len(self.samples), "memory_sample_interval_seconds": 2}


def run(request_path: Path) -> None:
    request_path = request_path.resolve()
    root = Path.cwd().resolve()
    task = load_toml(request_path)
    for name, checksum in task["input_hashes"].items():
        if file_sha256(root / name) != checksum:
            raise ValueError(f"Smoke input changed: {name}")
    verify(root, task["sar_backend"])
    validate_partitions(root)
    source = root / "rxnresid"
    backend = get_backend("rxnresid")
    output = root.parent / "results" / task["task_id"]
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for case in task["cases"]:
        directory = output / case["id"]
        directory.mkdir()
        recipe = {"epochs": case["epochs"], "batch_size_paths": case["batch_size_paths"],
                  "device": "auto", "mixed_precision": "no", "seed": task["seed"]}
        config, extra = rxnresid_hyperparameters(load_base_config(source), case["hyperparameters"])
        if extra:
            raise ValueError("Sampling smoke does not alter the native refit schedule")
        write_json(directory / "recipe.json", {"recipe": recipe, "hyperparameters": case["hyperparameters"]})
        previous = None
        for phase, filename in (("initial", "initial.csv"), ("refit", "expanded.csv")):
            work = root.parent / "work" / case["id"] / phase
            work.mkdir(parents=True)
            data = root / filename
            gpu = GpuMonitor()
            gpu.thread.start()
            started = time.monotonic()
            try:
                if previous is None:
                    split = work / "split.json"
                    write_all_train_manifest(data, split)
                    native = work / "config.yaml"
                    write_round_config(native, config, training_csv=data, split_manifest=split,
                                       output_dir=work, **recipe)
                    command = backend.training_command(
                        python_executable=sys.executable, source_directory=source,
                        config=str(native), fold_index=0, output=str(work / "model"),
                        epochs=recipe["epochs"], batch_size=recipe["batch_size_paths"],
                        device="auto", mixed_precision="no", seed=task["seed"])
                    with (work / "train.log").open("w") as log:
                        subprocess.run(command, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
                    checkpoint = work / "model/checkpoint.pt"
                else:
                    checkpoint = fit_all_revealed(data, work, recipe, source=source, previous=previous)
                train_seconds = time.monotonic() - started
                memory = gpu.finish()
                write_json(directory / f"{phase}-timing.json", {"train_seconds": train_seconds, **memory})
                if not checkpoint.is_file():
                    raise ValueError("Training produced no checkpoint")
                prediction_path = directory / f"{phase}-predictions.csv"
                command = backend.inference_command(
                    python_executable=sys.executable, source_directory=source,
                    checkpoint=str(checkpoint), data=str(root / "monitor.csv"),
                    output=str(prediction_path), batch_size=512,
                    component_id_columns=("ene_id", "diene_id"), cpu=False)
                infer_started = time.monotonic()
                with (directory / f"{phase}-predict.log").open("w") as log:
                    subprocess.run(command, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
                inference_seconds = time.monotonic() - infer_started
                predictions = rows(prediction_path)
                expected = rows(root / "monitor.csv")
                score = monitor_metrics(predictions, expected)
                import torch

                frozen = torch.load(checkpoint, map_location="cpu", weights_only=False)
                training_summary = frozen["refit_summary" if phase == "refit" else "training_summary"]
                if training_summary["epochs_completed"] != recipe["epochs"]:
                    raise ValueError("Training did not complete the requested epoch budget")
                write_json(directory / f"{phase}-effective-config.json", frozen["config"])
                record = {"case": case["id"], "phase": phase, "epochs": recipe["epochs"],
                          "batch_size_paths": recipe["batch_size_paths"], "train_seconds": train_seconds,
                          "inference_seconds": inference_seconds,
                          "train_pairs": len({pair(r) for r in rows(data)}), "train_paths": len(rows(data)),
                          "monitor_pairs": len({pair(r) for r in predictions}),
                          "metrics": score, "checkpoint_sha256": file_sha256(checkpoint),
                          "training_summary": training_summary,
                          **memory,
                          "label_quality": "DPA", "evaluation_role": "revealed development monitor; no GT"}
                results.append(record)
                write_json(directory / f"{phase}-summary.json", record)
                print(json.dumps(record), flush=True)
                previous = checkpoint
            finally:
                gpu.finish()
                # Final model metadata/logs only; neither upload data nor intermediate weights.
                import shutil

                diagnostics = directory / phase
                diagnostics.mkdir(exist_ok=True)
                for name in ("config.yaml", "train.log", "model/training_summary.json",
                             "model/refit_summary.json", "model/history.json", "model/refit_history.json",
                             "model/resolved_run.json"):
                    item = work / name
                    if item.is_file():
                        shutil.copyfile(item, diagnostics / item.name)
        write_json(output / "summary.json", {"request_sha256": file_sha256(request_path), "results": results})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    run(parser.parse_args().request)


if __name__ == "__main__":
    main()
