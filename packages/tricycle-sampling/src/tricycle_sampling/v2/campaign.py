"""Persistent five-seed v2 replay, one shared Bohr group, explicit live execution."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import plistlib
import shutil
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tricycle_bohrsubmit.archives import extract_archive
from tricycle_bohrsubmit.lifecycle import classify_status
from tricycle_core.asset_store import externalize_tree
from tricycle_core.io import file_sha256, write_json

from tricycle_sampling.replay.campaign import (
    ensure_job_group,
    job_spec,
    reconcile_timeout_submission,
    timeout_error,
)
from tricycle_sampling.replay.inputs import input_file, verify_inputs

from . import replay
from .contracts import ZERO, Cost, Policy, Snapshot, require
from .session import initialize, propose, settle, status


def charge(identifier: str, kind: str, cost: Cost, pair_id: str = "") -> dict[str, Any]:
    return {"charge_id": identifier, "kind": kind, "cost": asdict(cost), "pair_id": pair_id}


def extract(current: Path, config: dict[str, Any]) -> Path:
    destination = current / "result"
    if destination.exists():
        result = destination
    else:
        download = current / "download"
        reports = list(download.rglob("worker-report.json"))
        if not reports:
            for archive in download.rglob("*.zip"):
                extract_archive(archive, download / "extracted")
            reports = list(download.rglob("worker-report.json"))
        require(len(reports) == 1, "Expected one complete v2 worker report")
        result = reports[0].parent
    report = replay.read(result / "worker-report.json")
    require(
        report["request_sha256"] == file_sha256(input_file(current, "request.json")),
        "Wrong request result",
    )
    require(report["sar_backend"] == config["sar_backend"], "Wrong SAR backend result")
    required = {
        "checkpoint.pt",
        "monitor-predictions.csv",
    }
    request = replay.read(input_file(current, "request.json"))
    if "evaluation.csv" in request["input_hashes"]:
        required.update({"evaluation.json", "evaluation-predictions.csv"})
    if request["need_decision"]:
        required.add("candidate-predictions.csv")
    require(required <= set(report["outputs"]), "Incomplete SAR result")
    for name, checksum in report["outputs"].items():
        target = (result / name).resolve()
        require(target.is_relative_to(result.resolve()), "Unsafe output path")
        require(file_sha256(target) == checksum, f"Output changed: {name}")
    platform = replay.read(result / "platform-time.json")
    require(platform["exit_code"] == 0 and platform["wall_seconds"] >= 0, "Failed worker execution")
    if not destination.exists():
        shutil.copytree(result, destination)
        reference = externalize_tree(destination, Path(config["asset_store"]))
        write_json(current / "result-asset-reference.json", reference)
    return destination


def consume(
    root: Path, state: dict[str, Any], config: dict[str, Any], result: Path
) -> dict[str, Any]:
    """Commit observed costs/model evidence; GT metrics never reach acquisition."""
    seed_dir = root / f"seed-{state['seed']:02d}"
    policy = Policy.read({**config["policy"], "seed": state["seed"]})
    after = replay.snapshot(result, state, policy)
    wall = replay.read(result / "platform-time.json")["wall_seconds"]
    overhead = Cost(wall * config["cpu_cores"] / 3600, wall * config["gpu_count"] / 3600, 0)
    model_status = replay.read(result / "worker-report.json")["update_status"]
    round_index = state["round"]
    controller = seed_dir / "controller"
    if round_index == 0:
        observations = replay.historical_observations(state["selected_ids"], state, config, None)
        charges = [
            charge(
                "sampling-" + o["pair"]["pair_id"],
                "sampling",
                Cost.read(o["cost"]),
                o["pair"]["pair_id"],
            )
            for o in observations
        ]
        charges += [
            charge("monitor-" + i, "monitor_labels", Cost(state["initial_costs"][i], 0, 0), i)
            for i in state["monitor_ids"]
        ]
        charges += [
            charge("bootstrap-sar", "sar_update", overhead),
            charge("bootstrap-agent", "agent_call", ZERO),
            charge("bootstrap-gain", "gain_estimation", ZERO),
        ]
        if not (controller / "records.sqlite").exists():
            initialize(
                controller,
                policy,
                {
                    "roles": {
                        "sampling_pairs": state["sampling_ids"],
                        "monitor_pairs": state["monitor_ids"],
                        "final_test_pairs": [],
                    },
                    "history": observations,
                    "charges": charges,
                    "snapshot": asdict(after),
                },
            )
    else:
        action = replay.read(result.parent / "action.json")
        before = Snapshot.read(
            replay.read(seed_dir / f"round-{round_index - 1:04d}" / "snapshot.json")
        )
        observations = replay.historical_observations(state["new_ids"], state, config, before)
        charges = [
            charge(
                "sampling-" + o["pair"]["pair_id"],
                "sampling",
                Cost.read(o["cost"]),
                o["pair"]["pair_id"],
            )
            for o in observations
        ]
        charges += [
            charge(f"sar-{round_index}", "sar_update", overhead),
            charge(
                f"gain-{round_index}",
                "gain_estimation",
                Cost(action["measured_decision_cpu_core_hours"], 0, 0),
            ),
            charge(f"agent-{round_index}", "agent_call", ZERO),
        ]
        settle(
            controller,
            {
                "round": action["round"],
                "action_sha256": action["action_sha256"],
                "charges": charges,
                "observations": observations,
                "snapshot": asdict(after),
                "update_status": model_status,
                "agent_review": "Deterministic gain/cost controller; no paid agent invocation.",
            },
        )
    write_json(result.parent / "snapshot.json", asdict(after))
    settled = status(controller)
    # This report is evaluation-only. No branch or ranking reads GT values.
    evaluation = replay.read(result / "evaluation.json") if config["evaluate_gt"] else None
    write_json(
        result.parent / "trajectory-point.json",
        {
            "round": round_index,
            "pair_count": len(state["selected_ids"]) + len(state["monitor_ids"]),
            "sampling_cpu_core_hours": sum(o["cost"]["cpu_core_hours"] for o in settled["history"])
            + sum(state["initial_costs"][i] for i in state["monitor_ids"]),
            "complete_cost": settled["spent"],
            **({"gt_mae": evaluation["mae"]} if evaluation is not None else {}),
            "dpa_monitor_mae": after.mae,
            "final_monitor_release": not after.candidates,
            "model_sha256": after.model_sha256,
        },
    )
    if settled["status"] == "completed":
        state["phase"] = "complete"
        return state
    action = propose(controller, asdict(after))
    require(
        action["action"] == "sample" and action["selected_ids"], "Nonempty acquisition required"
    )
    state["round"] += 1
    state["new_ids"] = action["selected_ids"]
    state["selected_ids"] = [*state["selected_ids"], *action["selected_ids"]]
    current = seed_dir / f"round-{state['round']:04d}"
    current.mkdir(exist_ok=True)
    write_json(current / "action.json", action)
    state["phase"] = "prepare"
    return state


def tick(
    root: Path, seed: int, gateway: Any = None, *, allow_submit: bool = False
) -> dict[str, Any]:
    seed_dir = root / f"seed-{seed:02d}"
    with (seed_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = replay.read(seed_dir / "state.json")
        if state["phase"] in {"complete", "failed"}:
            return state
        config = replay.verify(root)
        current = seed_dir / f"round-{state['round']:04d}"
        try:
            if state["phase"] == "prepare":
                replay.stage_round(root, state, config)
                state["phase"] = "submit"
            if gateway is None:
                write_json(seed_dir / "state.json", state)
                return state
            if state["phase"] == "submit" and allow_submit:
                verify_inputs(current)
                receipt = current / "submission.json"
                if receipt.exists():
                    state["external_id"] = replay.read(receipt)["external_id"]
                else:
                    if (current / "submission-inflight.json").exists():
                        if not reconcile_timeout_submission(current, gateway):
                            return state
                        if receipt.exists():
                            state.update(
                                external_id=replay.read(receipt)["external_id"], phase="monitor"
                            )
                            write_json(seed_dir / "state.json", state)
                            return state
                    group = ensure_job_group(root, config, gateway)
                    spec = job_spec(current, state, config, group_id=group)
                    write_json(current / "job-spec.json", spec.to_dict())
                    write_json(
                        current / "submission-inflight.json",
                        {"job_name": spec.name, "started_at": time.time()},
                    )
                    try:
                        identifier = gateway.submit(spec)
                    except Exception as exc:
                        if timeout_error(exc):
                            marker = replay.read(current / "submission-inflight.json")
                            write_json(
                                current / "submission-inflight.json",
                                {**marker, "timeout_error": str(exc)},
                            )
                        raise
                    write_json(
                        receipt,
                        {"external_id": identifier, "job_name": spec.name, "job_group_id": group},
                    )
                    state["external_id"] = identifier
                state["phase"] = "monitor"
                write_json(seed_dir / "state.json", state)
            if state["phase"] == "monitor":
                remote = gateway.status(state["external_id"])
                write_json(current / "remote-status.json", remote)
                terminal, result = classify_status(remote["status"])
                if terminal:
                    state.update(phase="download", remote_result=result)
                    write_json(seed_dir / "state.json", state)
            if state["phase"] == "download":
                if not (current / "download-complete.json").exists():
                    gateway.download(state["external_id"], current / "download")
                    write_json(
                        current / "download-complete.json", {"external_id": state["external_id"]}
                    )
                require(
                    state["remote_result"] == "SUCCEEDED",
                    "SAR execution failed; partial outputs retained for recovery",
                )
                result_path = extract(current, config)
                state = consume(root, state, config, result_path)
        except Exception as exc:
            write_json(
                current / "last-error.json",
                {"type": type(exc).__name__, "error": str(exc), "at": time.time()},
            )
            # Preserve the phase for transient adapter failures and uncertain submissions.
            # Scientific/result validation failures require explicit execution recovery.
            if isinstance(exc, ValueError) and state["phase"] != "submit":
                state["phase"] = "failed"
            state["last_error"] = str(exc)
            write_json(seed_dir / "state.json", state)
            raise
        write_json(seed_dir / "state.json", state)
        return state


def watch(root: Path, *, live: bool, allow_submit: bool, once: bool) -> None:
    config = replay.verify(root)

    def advance(seed: int) -> dict[str, Any]:
        gateway = None
        if live:
            from tricycle_bohrsubmit.gateway import BohrCliConfig, BohrCliGateway

            gateway = BohrCliGateway(BohrCliConfig(submit_retry_mode="none"))
        return tick(root, seed, gateway, allow_submit=allow_submit)

    while True:
        with ThreadPoolExecutor(max_workers=len(config["seeds"])) as pool:
            futures = [pool.submit(advance, seed) for seed in config["seeds"]]
            for future in futures:
                try:
                    state = future.result()
                    print(
                        json.dumps(
                            {
                                k: state.get(k)
                                for k in ("seed", "round", "phase", "external_id", "last_error")
                            }
                        ),
                        flush=True,
                    )
                except Exception as exc:
                    print(json.dumps({"error": str(exc)}), flush=True)
        if (
            once
            or not live
            or all(
                replay.read(root / f"seed-{seed:02d}/state.json")["phase"] in {"complete", "failed"}
                for seed in config["seeds"]
            )
        ):
            return
        time.sleep(60)


def service_file(root: Path) -> Path:
    config = replay.verify(root)
    path = root / "supervisor.plist"
    payload = {
        "Label": "org.tricycle." + config["experiment_id"],
        "ProgramArguments": [
            sys.executable,
            "-m",
            "tricycle_sampling.v2.campaign",
            "watch",
            "--run-dir",
            str(root),
            "--live",
            "--allow-submit",
        ],
        "WorkingDirectory": str(Path.cwd()),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 60,
        "StandardOutPath": str(root / "supervisor.log"),
        "StandardErrorPath": str(root / "supervisor.stderr.log"),
        "EnvironmentVariables": {"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    }
    with path.open("wb") as stream:
        plistlib.dump(payload, stream)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "watch", "status", "service-file"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--allow-submit", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if args.action == "prepare":
        require(not args.live and not args.allow_submit, "Preparation is local only")
        require(
            args.request is not None and args.policy is not None,
            "Explicit request and policy required",
        )
        replay.prepare(
            root, replay.read(args.request), Policy.read(tomllib.loads(args.policy.read_text()))
        )
        watch(root, live=False, allow_submit=False, once=True)
    elif args.action == "watch":
        watch(root, live=args.live, allow_submit=args.allow_submit, once=args.once)
    elif args.action == "service-file":
        print(service_file(root))
    else:
        config = replay.verify(root)
        print(
            json.dumps(
                [replay.read(root / f"seed-{seed:02d}/state.json") for seed in config["seeds"]],
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
