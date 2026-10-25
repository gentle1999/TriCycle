"""One v2 SAR update using the unchanged shared RxnResid backend.

Only revealed DPA training/monitor labels and structure-only remaining candidates
are delivered. GT evaluation stays in a separate output, never the controller.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

from tricycle_core.io import file_sha256, write_delimited, write_json
from tricycle_sar.sampling_runtime import verify

from tricycle_sampling import trajectory_worker as baseline
from tricycle_sampling.replay.results import publish_training_results
from tricycle_sampling.replay.worker import fit, metrics, predict

from .contracts import require
from .replay import read, rows


def run(request_path: Path) -> None:
    request_path = request_path.resolve()
    root = request_path.parent
    request = read(request_path)
    evaluate_gt = "evaluation.csv" in request["input_hashes"]
    for name, checksum in request["input_hashes"].items():
        require(file_sha256(root / name) == checksum, f"Worker input changed: {name}")
    verify(root, request["sar_backend"])
    require(
        request["source_revision"] == request["sar_backend"]["source_revision"],
        "SAR source differs",
    )
    os.chdir(root)
    baseline.ROOT = root
    output, work = root / "outputs/round", root / "work/round"
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    previous = root / "previous.pt"
    require(
        request["round_index"] > 0 or not previous.exists(), "Bootstrap must start from scratch"
    )
    try:
        if request["reuse_checkpoint"]:
            require(previous.exists(), "No checkpoint to reuse")
            checkpoint = previous
        else:
            checkpoint = fit(
                root / "training.csv",
                work / "full-fit",
                request["training"],
                previous if previous.exists() else None,
            )
        shutil.copyfile(checkpoint, output / "checkpoint.pt")
        checkpoint = output / "checkpoint.pt"
        if request["reuse_checkpoint"]:
            wanted = {r["path_id"] for r in rows(root / "candidates.csv")}
            candidates = [
                r
                for r in rows(root / "previous-candidate-predictions.csv")
                if r["path_id"] in wanted
            ]
            require(
                {r["path_id"] for r in candidates} == wanted,
                "Previous candidate predictions incomplete",
            )
            if candidates:
                write_delimited(
                    output / "candidate-predictions.csv", list(candidates[0]), candidates
                )
            for name in (
                "monitor-predictions.csv",
                *(("evaluation-predictions.csv",) if evaluate_gt else ()),
            ):
                shutil.copyfile(root / ("previous-" + name), output / name)
            monitor = rows(output / "monitor-predictions.csv")
        else:
            if request["need_decision"]:
                predict(
                    checkpoint,
                    root / "candidates.csv",
                    output / "candidate-predictions.csv",
                    request["training"],
                )
            monitor = predict(
                checkpoint,
                root / "monitor.csv",
                output / "monitor-predictions.csv",
                request["training"],
            )
        write_json(
            output / "monitor-metrics.json",
            {
                **metrics(monitor),
                "quality": "DPA",
                "role": "development-feedback",
                "final_training_release": request["final_monitor_release"],
            },
        )
        if evaluate_gt:
            evaluation = (
                rows(output / "evaluation-predictions.csv")
                if request["reuse_checkpoint"]
                else predict(
                    checkpoint,
                    root / "evaluation.csv",
                    output / "evaluation-predictions.csv",
                    request["training"],
                )
            )
            write_json(
                output / "evaluation.json",
                {
                    **metrics(evaluation),
                    "quality": "GT",
                    "role": "fixed-space-evaluation-only",
                    "target_sha256": request["input_hashes"]["evaluation.csv"],
                },
            )
        require(len(monitor) == len(rows(root / "monitor.csv")), "Monitor paths missing")
    finally:
        publish_training_results(work, output)
    write_json(
        output / "worker-report.json",
        {
            "schema": "tricycle.intelligent-v2-sar-worker/v1",
            "request_sha256": file_sha256(request_path),
            "sar_backend": request["sar_backend"],
            "source_revision": request["source_revision"],
            "worker_seconds": time.monotonic() - started,
            "update_status": "skipped_no_labels" if request["reuse_checkpoint"] else "completed",
            "outputs": {
                p.relative_to(output).as_posix(): file_sha256(p)
                for p in output.rglob("*")
                if p.is_file()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    run(parser.parse_args().request)
