"""Operate an explicitly authorized training-to-comparison handoff.

Default mode only prints the supplied request. --live polls via the existing SSH
gateway, downloads selected artifacts, archives verified weights, and executes
the request's explicit diagnostic commands. It never resumes training or retries
an ambiguous inference submission. Run one controller per request directory.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
import tomllib
from pathlib import Path

from tricycle_rits.ssh import OpenSshRitsGateway, RitsSshFinetuneRequest


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def archive_checkpoint(download, archive, expected_epoch, expected_step, metadata):
    """Require the native final-checkpoint receipt and successful functional check."""
    if archive.exists():
        raise FileExistsError(f"Refusing to replace existing archive: {archive}")
    checkpoint = json.loads((download / "final-checkpoint.json").read_text())
    functional = json.loads((download / "finetuned-report.json").read_text())
    if (checkpoint["epoch"], checkpoint["global_step"]) != (expected_epoch, expected_step):
        raise ValueError("Training did not reach the requested final epoch/step")
    if functional["status"] != "passed" or functional["structures"] != 16:
        raise ValueError("Final functional inference did not pass for all 16 reactions")
    source = download / "last.ckpt"
    if digest(source) != checkpoint["sha256"]:
        raise ValueError("Downloaded checkpoint hash differs from the native final receipt")
    # Publish a complete archive atomically. Existing archives must be reviewed,
    # never overwritten by an automatic recovery.
    staging = archive.with_name(archive.name + ".staging")
    staging.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, staging / "gt_full_stereo_fixed.ckpt")
    if digest(staging / "gt_full_stereo_fixed.ckpt") != checkpoint["sha256"]:
        raise ValueError("Archived checkpoint copy failed hash verification")
    for name in ("final-checkpoint.json", "finetuned-report.json", "resolved-config.yaml", "runtime.json"):
        shutil.copyfile(download / name, staging / name)
    record = {**metadata, "checkpoint_sha256": checkpoint["sha256"],
              "epoch": checkpoint["epoch"], "global_step": checkpoint["global_step"],
              "checkpoint": "gt_full_stereo_fixed.ckpt", "functional_inference": functional,
              "claim": "Final full-data training checkpoint; not heldout or TS-validity validation"}
    save(staging / "manifest.json", record)
    if archive.exists():
        raise FileExistsError(f"Refusing to replace existing archive: {archive}")
    staging.rename(archive)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.request.read_text())
    if not args.live:
        print(json.dumps(cfg, indent=2))
        return
    root = args.request.parent
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"pid": os.getpid(), "request_sha256": digest(args.request), "stage": "starting"}

        def phase(stage, **details):
            state.update(stage=stage, updated_at=datetime.datetime.now(datetime.UTC).isoformat(),
                         **details)
            save(root / "state.json", state)
            print(json.dumps(state), flush=True)

        def command(argv, log):
            with (root / log).open("w") as handle:
                subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT,
                               check=True, timeout=cfg["command_timeout_seconds"])

        try:
            for path, expected in cfg["source_hashes"].items():
                if digest(path) != expected:
                    raise ValueError(f"Bound input changed: {path}")
            request = RitsSshFinetuneRequest.from_mapping(
                tomllib.loads(Path(cfg["download_request"]).read_text()), operation="download",
            )
            gateway = OpenSshRitsGateway()
            phase("waiting_for_training")
            deadline = time.monotonic() + cfg["maximum_wait_seconds"]
            while True:
                status = gateway.status(request, request.job_id)
                save(root / "training-status.json", status)
                if status["state"] == "succeeded":
                    break
                if status["state"] not in {"running", "created"}:
                    raise RuntimeError(f"Training unavailable or failed: {status}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Training completion was not observed within the requested bound")
                time.sleep(cfg["poll_seconds"])
            phase("downloading_training_outputs")
            downloaded = gateway.download(request, request.job_id)
            save(root / "training-download-receipt.json", {"files": downloaded})
            phase("archiving_checkpoint")
            archived = archive_checkpoint(
                Path(request.download_dir), Path(cfg["archive"]), cfg["final_epoch"],
                cfg["final_step"], cfg["archive_metadata"],
            )
            save(Path(cfg["training_completion_record"]), {
                "status": "passed", "archive": cfg["archive"],
                "checkpoint_sha256": archived["checkpoint_sha256"],
                "epoch": archived["epoch"], "global_step": archived["global_step"],
                "functional_inference": archived["functional_inference"],
            })
            phase("checkpoint_archived", checkpoint_sha256=archived["checkpoint_sha256"])
            # Bind the remote file used for inference to the downloaded archive.
            result = subprocess.run(cfg["remote_checkpoint_hash_command"], check=True,
                                    capture_output=True, text=True, timeout=120)
            if result.stdout.split()[0] != archived["checkpoint_sha256"]:
                raise ValueError("Remote inference weights differ from the archived checkpoint")
            for container in cfg["stopped_containers"]:
                result = subprocess.run(["docker", "--context", request.docker_context, "inspect", container,
                                         "--format", "{{.State.Running}}"], check=True,
                                        capture_output=True, text=True, timeout=120)
                if result.stdout.strip() != "false":
                    raise RuntimeError(f"Production queue unexpectedly active: {container}")
            phase("running_matched_batch_inference")
            command(cfg["inference_command"], "inference.log")
            phase("measuring_geometry")
            command(cfg["measurement_command"], "measurement.log")
            phase("downloading_comparison")
            comparison = RitsSshFinetuneRequest.from_mapping(
                tomllib.loads(Path(cfg["comparison_download_request"]).read_text()), operation="download",
            )
            files = gateway.download(comparison, comparison.job_id)
            save(root / "comparison-download-receipt.json", {"files": files})
            local = Path(comparison.download_dir)
            count = len(list((local / "gt-stereo-fixed").glob("seed_*/rxn_*.xyz")))
            if count != 400:
                raise ValueError(f"Expected 400 new conformers, found {count}")
            summary = json.loads((local / "report/comparison-summary.json").read_text())
            new = [g for g in summary["groups"] if g["checkpoint"] == "gt-stereo-fixed"]
            if {g["pilot_index"] for g in new} != {0, 2, 24, 43} or sum(g["samples"] for g in new) != 400:
                raise ValueError("Comparison route/sample coverage differs from the approved request")
            report = Path(cfg["report_dir"])
            shutil.copytree(local / "report", report)
            save(report / "provenance.json", {"request": str(args.request),
                 "request_sha256": digest(args.request), "archive": cfg["archive"],
                 "checkpoint_sha256": archived["checkpoint_sha256"], "raw_candidates": str(local / "gt-stereo-fixed"),
                 "baseline": cfg["baseline"], "production_queues_resumed": False})
            phase("complete", report=str(report / "REPORT.md"), new_conformers=count,
                  production_queues_resumed=False)
        except Exception as error:
            phase("failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
