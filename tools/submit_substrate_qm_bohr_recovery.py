#!/usr/bin/env python3
"""Advance a checked Bohr substrate continuation, one durable step at a time.

The default invocation is read-only. ``--live --watch`` keeps the next wave
behind the prior wave and releases it automatically after the ORCA-only smoke
has been downloaded and independently validated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
import tomllib
from datetime import datetime
from pathlib import Path

from tricycle_reactionopt import substrate_qm as protocol


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _event(directory: Path, step: str, detail: str) -> None:
    record = {"at": datetime.now().astimezone().isoformat(),
              "step": step, "detail": detail}
    with (directory / "controller-events.jsonl").open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def _run(args: list[str], directory: Path, step: str) -> None:
    result = subprocess.run(
        args, cwd=Path(__file__).resolve().parents[1],
        text=True, capture_output=True, check=False,
    )
    log_dir = directory / "controller-logs"
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    (log_dir / f"{timestamp}-{step}.json").write_text(json.dumps({
        "command": args, "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr,
    }, indent=2) + "\n")
    _event(directory, step, f"returncode={result.returncode}")
    if result.returncode:
        raise RuntimeError(f"{step} failed; inspect controller-logs")


def _smoke_acceptance(plan_dir: Path, run_dir: Path, expected_name: str) -> None:
    if (plan_dir / "smoke-acceptance.json").exists():
        return
    submit = list(csv.DictReader(
        (run_dir / "submit-results.tsv").open(), delimiter="\t"
    ))
    if len(submit) != 1 or submit[0]["status"] != "SUBMITTED":
        raise ValueError("ORCA smoke has no successful submission receipt")
    job_id = submit[0]["job_id"]
    result_dir = run_dir / "downloads" / f"worker-000-job-{job_id}" / job_id / "results"
    status_path = result_dir / expected_name / "status.json"
    output_path = result_dir / expected_name / f"{expected_name}.orcaout"
    status = json.loads(status_path.read_text())
    if not (status.get("complete") and status.get("gaussian_reused") and
            status.get("orca") == "accepted"):
        raise ValueError("ORCA-only smoke did not pass its scientific gate")
    energy = protocol.validate_orca(output_path.read_text(errors="replace"))
    if status.get("orca_energy_hartree") != energy:
        raise ValueError("ORCA smoke energy differs from the output")
    protocol._atomic_json(plan_dir / "smoke-acceptance.json", {
        "job_id": job_id, "name": expected_name,
        "orca_energy_hartree": energy,
        "orca_output_sha256": _hash(output_path),
        "status_sha256": _hash(status_path),
    })
    _event(plan_dir, "smoke-acceptance", expected_name)


def _wave_acceptance(plan_dir: Path, run_dir: Path, request: Path, number: int) -> None:
    acceptance = plan_dir / f"wave-{number:03d}-acceptance.json"
    if acceptance.exists():
        return
    data = tomllib.loads(request.read_text())
    receipts = list(csv.DictReader(
        (run_dir / "submit-results.tsv").open(), delimiter="\t"
    ))
    if len(receipts) != data["workers"]:
        raise ValueError(f"wave {number} submission receipt count differs")
    counts = {"tasks": 0, "gaussian_accepted": 0,
              "gaussian_rejected": 0, "orca_accepted": 0,
              "orca_rejected": 0}
    for index, receipt in enumerate(receipts):
        if receipt["worker"] != f"worker-{index:03d}" or receipt["status"] != "SUBMITTED":
            raise ValueError(f"wave {number} has an incomplete submission receipt")
        job_id = receipt["job_id"]
        results = (run_dir / "downloads" /
                   f"worker-{index:03d}-job-{job_id}" / job_id / "results")
        summary = json.loads((results / "summary.json").read_text())
        partition = Path(data["worker_common_paths"][index][0])
        expected = json.loads(partition.read_text())
        if (summary["partition_file"] != partition.name or
                summary["task_count"] != len(expected["tasks"]) or
                summary["completed"] != len(expected["tasks"]) or
                summary["errors"]):
            raise ValueError(f"wave {number} worker {index} is incomplete")
        for key in counts:
            if key == "tasks":
                counts[key] += summary["task_count"]
            else:
                counts[key] += summary[key]
        for task in expected["tasks"]:
            if "gaussian_reuse" not in task:
                continue
            status = json.loads((results / task["name"] / "status.json").read_text())
            if not status.get("gaussian_reused"):
                raise ValueError(f"wave {number} repeated accepted Gaussian: {task['name']}")
        if summary["orca_rejected"]:
            for task in expected["tasks"]:
                status_path = results / task["name"] / "status.json"
                status = json.loads(status_path.read_text())
                if status.get("orca") != "rejected":
                    continue
                output = results / task["name"] / f"{task['name']}.orcaout"
                if output.exists() and "MPI_Type_match_size" in output.read_text(errors="replace"):
                    raise ValueError(f"wave {number} still has the Open MPI startup failure")
    protocol._atomic_json(acceptance, {
        "wave": number, "request_sha256": _hash(request), **counts,
    })
    _event(plan_dir, "wave-acceptance", json.dumps(counts, sort_keys=True))


def _run_state(directory: Path) -> tuple[str, str]:
    state = tomllib.loads((directory / "run.toml").read_text())
    return state["run"]["status"], state["resume"]["next_action"]


def _advance_run(plan_dir: Path, request: Path, name: str, *, live: bool) -> str:
    request_data = tomllib.loads(request.read_text())
    run_dir = Path(request_data["out_dir"])
    if not (run_dir / "run.toml").exists():
        if not live:
            return f"prepare {name}"
        _run(["uv", "run", "--package", "tricycle-agent", "tricycle-agent",
              "run", "bohr.batch.prepare", str(request), "--run-id", name],
             plan_dir, f"prepare-{name}")
        return f"prepared {name}"
    status, action = _run_state(run_dir)
    if not action:
        if status != "downloaded":
            raise ValueError(f"{name} ended without a complete download: {status}")
        return f"downloaded {name}"
    if not live:
        return f"{action} {name}"
    _run(["uv", "run", "--package", "tricycle-agent", "tricycle-agent",
          "resume", "--run-dir", str(run_dir), "--live"],
         plan_dir, f"advance-{name}")
    return f"advanced {name}: {action}"


def advance(plan_dir: Path, *, live: bool) -> str:
    plan = json.loads((plan_dir / "submission-plan.json").read_text())
    if plan["schema_version"] != "substrate-qm-bohr-submission-plan-v1":
        raise ValueError("unsupported submission plan")
    smoke_request = Path(plan["smoke_request"])
    if _hash(smoke_request) != plan["smoke_request_sha256"]:
        raise ValueError("ORCA smoke request changed")
    for wave in plan["waves"]:
        if _hash(Path(wave["request"])) != wave["request_sha256"]:
            raise ValueError("Bohr wave request changed")
    smoke_name = "substrate-qm-recovery-smoke"
    smoke_result = _advance_run(plan_dir, smoke_request, smoke_name, live=live)
    if smoke_result != f"downloaded {smoke_name}":
        return smoke_result
    smoke_dir = Path(tomllib.loads(smoke_request.read_text())["out_dir"])
    if not live and not (plan_dir / "smoke-acceptance.json").exists():
        return "validate ORCA smoke"
    _smoke_acceptance(plan_dir, smoke_dir, plan["smoke_name"])
    for wave in plan["waves"]:
        request = Path(wave["request"])
        name = f"substrate-qm-recovery-wave-{wave['number']:03d}"
        result = _advance_run(plan_dir, request, name, live=live)
        if result != f"downloaded {name}":
            return result
        if not live and not (plan_dir / f"wave-{wave['number']:03d}-acceptance.json").exists():
            return f"validate {name}"
        run_dir = Path(tomllib.loads(request.read_text())["out_dir"])
        _wave_acceptance(plan_dir, run_dir, request, wave["number"])
    return "all Bohr continuation waves downloaded"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan_dir", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=300)
    args = parser.parse_args()
    if args.watch and (not args.live or args.interval < 60):
        raise ValueError("watch requires --live and at least a 60-second interval")
    while True:
        message = advance(args.plan_dir, live=args.live)
        print(message, flush=True)
        if not args.watch or message == "all Bohr continuation waves downloaded":
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
