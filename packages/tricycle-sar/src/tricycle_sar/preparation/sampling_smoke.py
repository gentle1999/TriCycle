"""Prepare a bounded proxy-only speed/accuracy comparison for sampling training."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from tricycle_core.io import file_sha256, write_delimited, write_json
from tricycle_core.toml import dump_toml, load_toml

from tricycle_sar.delivery import freeze
from tricycle_sar.diagnostics.sampling_smoke import pair, rows, validate_partitions
from tricycle_sar.sampling_runtime import stage, worker_launcher


def prepare(dataset: Path, output: Path, *, project_id: str, group_name: str,
            dataset_sha256: str, initial_pairs: int = 800, added_pairs: int = 40,
            monitor_pairs: int = 160, seed: int = 42,
            batch_sizes: tuple[int, ...] = (128, 256, 512),
            epoch_budgets: tuple[int, ...] = (150, 300), include_original: bool = True) -> Path:
    if file_sha256(dataset) != dataset_sha256:
        raise ValueError("Frozen proxy labels changed")
    if not 0 < monitor_pairs < initial_pairs or added_pairs < 1:
        raise ValueError("Invalid revealed-data partition sizes")
    for name, values in (("batch_sizes", batch_sizes), ("epoch_budgets", epoch_budgets)):
        if not values or len(set(values)) != len(values) or any(type(n) is not int or n < 1 for n in values):
            raise ValueError(f"{name} requires unique positive integers")
    if include_original and 512 not in batch_sizes:
        raise ValueError("The original control requires a 512-path batch worker")
    data = rows(dataset)
    ids = sorted({pair(r) for r in data})
    if len(ids) < initial_pairs + added_pairs:
        raise ValueError("Insufficient labeled pairs")
    random.Random(seed).shuffle(ids)
    monitor = set(ids[:monitor_pairs])
    initial = set(ids[monitor_pairs:initial_pairs])
    expanded = set(ids[monitor_pairs:initial_pairs + added_pairs])
    output.mkdir(parents=True, exist_ok=False)
    common = output / "common"
    backend = stage(common)
    profile = Path(__file__).parents[1] / "assets/rxnresid-cv-hyperparameters.toml"
    best = load_toml(profile)
    for name, selected in (("initial.csv", initial), ("expanded.csv", expanded), ("monitor.csv", monitor)):
        write_delimited(common / name, list(data[0]), [r for r in data if pair(r) in selected])
    validate_partitions(common)
    (common / "sar-run.sh").write_text(worker_launcher(module="tricycle_sar.diagnostics.sampling_smoke"))
    script = common / "__bohr_task_script.sh"
    script.write_text('#!/usr/bin/env bash\nset -euo pipefail\nrequest="$(realpath "$1")"\nexec bash "$(dirname "$0")/sar-run.sh" "$request"\n')
    hashes = {p.relative_to(common).as_posix(): file_sha256(p)
              for p in sorted(common.rglob("*")) if p.is_file()}
    specs = []
    for batch in batch_sizes:
        cases = [{"id": f"best-b{batch}-e{epochs}", "epochs": epochs,
                  "batch_size_paths": batch, "hyperparameters": best}
                 for epochs in epoch_budgets]
        if batch == 512 and include_original:
            cases.append({"id": "original-b512-e300", "epochs": 300,
                          "batch_size_paths": 512, "hyperparameters": {}})
        specs.append({"name": f"batch-{batch}", "task_id": f"batch-{batch}", "cases": cases})
    write_json(output / "design.json", {
        "schema": "tricycle.sampling-training-smoke/v1", "dataset": str(dataset.resolve()),
        "dataset_sha256": dataset_sha256, "best_profile_sha256": file_sha256(profile),
        "seed": seed, "initial_revealed_pairs": initial_pairs, "added_pairs": added_pairs,
        "monitor_pairs": monitor_pairs, "initial_training_pairs": len(initial),
        "refit_training_pairs": len(expanded), "label_quality": "DPA", "gt_used": False,
        "partition": "Seeded uniform draw of labeled pairs; monitor drawn within initial revealed set",
        "scope": "Single-seed train/refit development smoke, not a new sampling trajectory or GT benchmark",
        "selection": "Compare proxy MAE and train/refit wall time; retain Pareto candidates without claiming statistical superiority",
        "cases": specs, "inference_batch_size_paths": 512,
        "refit_schedule": "Unmodified shared checkpoint refit, including native learning-rate factor",
    })
    request = {
        "project_id": project_id, "auto_job_group": True, "job_group_name": group_name,
        "job_prefix": group_name, "workers": len(specs), "max_run_time": "90",
        "max_reschedule_times": "0", "extra_submit_args": ["--yes"],
        "image": backend["environment"]["image"], "machine_type": backend["environment"]["machine_type"],
        "script": str(script.resolve()),
        "common_paths": [str(p.resolve()) for p in sorted(common.iterdir()) if p != script],
        "backward_files": "worker.log,results",
        "task_defaults": {"seed": seed, "sar_backend": backend, "input_hashes": hashes},
        "task_specs": specs,
    }
    path = output / "bohr-smoke.toml"
    dump_toml(path, request)
    freeze(output, (common,))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--job-group-name", required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--epoch-budgets", type=int, nargs="+", default=[150, 300])
    parser.add_argument("--omit-original-control", action="store_true")
    args = parser.parse_args()
    print(prepare(args.dataset, args.out_dir, project_id=args.project_id,
                  group_name=args.job_group_name, dataset_sha256=args.dataset_sha256,
                  batch_sizes=tuple(args.batch_sizes), epoch_budgets=tuple(args.epoch_budgets),
                  include_original=not args.omit_original_control))


if __name__ == "__main__":
    main()
