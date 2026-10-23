from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tricycle_core import (
    CapabilityCatalog,
    ExecutionContext,
    InvalidRequestError,
    RunStore,
    SideEffectLevel,
    TaskPlan,
    TaskResult,
    TraceStore,
    canonical_json,
    sha256_value,
)
from tricycle_core.io import file_sha256 as _file_hash
from tricycle_core.toml import dump_toml

from .bootstrap import create_capability_catalog, create_registry
from .execution import CapabilityDispatcher
from .run_state import (
    _BATCH_CAPABILITIES,
    _PREPARATION_CAPABILITIES,
    copy_request,
    open_or_create,
    record_result,
    requested_run_dir,
    resume_request,
)
from .toml_requests import load_request


def _json(value: object, *, indent: int | None = None) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=indent, sort_keys=True))


def _add_execution_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--workdir", type=Path, default=Path("."))
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--live", action="store_true", help="allow external side effects")
    parser.add_argument("--confirm", action="store_true", help="confirm destructive actions")
    parser.add_argument("--bohr-config", type=Path, default=None, help="Bohr adapter TOML")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tricycle-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    from .campaign_cli import add_campaign_parser

    add_campaign_parser(subparsers)

    from tricycle_sampling.v2.cli import arguments as v2_arguments

    v2_arguments(subparsers.add_parser(
        "intelligent-sampling-v2", help="Prepare and operate the local cost-efficiency controller",
    ))

    regression = subparsers.add_parser(
        "regression-baseline", help="Plan or prepare a literature regression round for Bohr",
    )
    regression.add_argument("action", choices=("plan", "prepare"))
    regression.add_argument("--request", type=Path, required=True)
    regression.add_argument("--out-dir", type=Path)
    regression.add_argument("--expected-plan-sha256")
    regression.add_argument("--group-config", type=Path)
    regression.add_argument("--wheelhouse", type=Path)
    regression.add_argument("--retain-checkpoint", action="store_true")
    regression.add_argument("--retain-diagnostics", action="store_true")
    regression.add_argument("--job-group-name")
    regression.add_argument("--max-run-time", default="120")
    regression.add_argument("--cpu-threads", type=int, help="OpenMP thread budget for the CPU worker")

    trajectory = subparsers.add_parser(
        "regression-trajectory", help="Plan or prepare a matched-model regression trajectory for Bohr",
    )
    trajectory.add_argument("action", choices=("plan", "prepare"))
    trajectory.add_argument("--request", type=Path, required=True)
    trajectory.add_argument("--out-dir", type=Path)
    trajectory.add_argument("--group-config", type=Path)
    trajectory.add_argument("--wheelhouse", type=Path)
    trajectory.add_argument("--job-group-name")
    trajectory.add_argument("--max-run-time", default="120")
    trajectory.add_argument("--cpu-threads", type=int, help="OpenMP thread budget for the CPU worker")
    trajectory.add_argument("--training-timeout-seconds", type=int,
                            help="Wall-time limit for the entire trajectory training stage")

    subparsers.add_parser("plugins", help="list registered implementation components")
    subparsers.add_parser("capabilities", help="list Codex-facing capability manifests")

    plan = subparsers.add_parser(
        "plan",
        help="build a dry-run plan for a capability request",
    )
    plan.add_argument("capability_id")
    plan.add_argument("request", type=Path, help="path to a TOML request file")
    plan.add_argument("--run-id", default="cli-run")
    plan.add_argument("--workdir", type=Path, default=Path("."))

    run = subparsers.add_parser(
        "run", help="execute one independently callable capability and persist run.toml"
    )
    run.add_argument("capability_id")
    run.add_argument("request", type=Path, help="path to a TOML request file")
    _add_execution_options(run)

    inspect = subparsers.add_parser("inspect", help="inspect a persisted capability run")
    inspect.add_argument("--run-dir", type=Path, required=True)

    resume = subparsers.add_parser("resume", help="execute the next action recorded in a run.toml")
    resume.add_argument("--run-dir", type=Path, required=True)
    resume.add_argument("--workdir", type=Path, default=Path("."))
    resume.add_argument("--live", action="store_true", help="allow external side effects")
    resume.add_argument("--confirm", action="store_true", help="confirm destructive actions")
    resume.add_argument("--bohr-config", type=Path, default=None, help="Bohr adapter TOML")
    return parser


def _run_id_for(request_path: Path, requested: str | None) -> str:
    value = (requested or request_path.stem).strip()
    if not value:
        raise InvalidRequestError("run_id must not be empty")
    return value


def _run_directory_from_result(result: TaskResult, fallback: Path) -> Path:
    for artifact in result.outputs:
        if artifact.kind == "directory":
            return Path(artifact.location).resolve()
    return fallback.resolve()


def _persist_plan(run_dir: Path, plan: TaskPlan) -> tuple[Path, str]:
    """Persist the exact plan used for execution without flattening its payload."""

    plan_hash = sha256_value(plan.to_dict())
    values = {
        "schema": "tricycle.plan/v1",
        "task_id": plan.task_id,
        "plugin_id": plan.plugin_id,
        "operation": plan.operation,
        "plan_hash": plan_hash,
        "inputs_json": canonical_json([artifact.to_dict() for artifact in plan.inputs]),
        "parameters_json": canonical_json(plan.parameters),
        "metadata_json": canonical_json(plan.metadata),
    }
    # Use the shared deterministic TOML writer to generate the immutable bytes
    # before deciding whether an existing snapshot can be reused.
    primary_path = run_dir / "plan.toml"
    temporary = run_dir / ".plan.toml.candidate"
    dump_toml(temporary, values)
    expected = temporary.read_text(encoding="utf-8")
    temporary.unlink()
    if primary_path.is_file() and primary_path.read_text(encoding="utf-8") == expected:
        return primary_path, plan_hash
    if not primary_path.exists():
        dump_toml(primary_path, values)
        return primary_path, plan_hash

    # A run can legitimately contain a preparation plan followed by a
    # submission/status plan.  Keep the historical single-plan location for
    # the first plan, and put additional immutable plans under ``plans/``.
    safe_task_id = "".join(
        character if character.isalnum() or character in {".", "-", "_"} else "-"
        for character in plan.task_id
    ).strip("-") or "task"
    path = run_dir / "plans" / f"{safe_task_id}-{plan_hash[:16]}.toml"
    if path.is_file():
        if path.read_text(encoding="utf-8") != expected:
            raise InvalidRequestError(f"execution plan is immutable and differs: {path}")
    else:
        dump_toml(path, values)
    return path, plan_hash


def _record_trace_summary(store: RunStore | None, trace: TraceStore | None) -> None:
    if store is None or trace is None:
        return
    verification = trace.verify()
    store.update(
        trace={
            "schema": "tricycle.trace/v1",
            "path": str(trace.events_path.relative_to(store.run_dir)),
            "last_seq": verification.last_seq,
            "last_hash": verification.last_hash,
        }
    )


def _failure_state(
    store: RunStore | None,
    *,
    capability_id: str,
    catalog: CapabilityCatalog,
    dry_run: bool,
    error: Exception,
) -> None:
    if store is None:
        return
    manifest = catalog.get(capability_id).manifest
    retry_action = ""
    if manifest.resumable:
        retry_action = capability_id
    current = store.read()
    execution = current.get("execution", {})
    try:
        attempt = int(execution.get("attempt", 0)) + 1 if isinstance(execution, dict) else 1
    except (TypeError, ValueError):
        attempt = 1
    store.update(
        status="failed",
        phase="error",
        next_action=retry_action,
        action=capability_id,
        attempt=attempt,
        execution={"dry_run": dry_run},
        error={"type": type(error).__name__, "message": str(error)},
    )


def _execute_capability(
    capability_id: str,
    request_path: Path,
    request: Mapping[str, Any],
    *,
    catalog: CapabilityCatalog,
    run_id: str,
    workdir: Path,
    run_dir: Path | None,
    live: bool,
    confirm: bool,
    bohr_config: Path | None,
    reuse_existing: bool,
) -> tuple[TaskResult, RunStore]:
    dry_run = not live
    effective_request = dict(request)
    target_dir = (
        run_dir.resolve() if run_dir is not None
        else requested_run_dir(effective_request, workdir, run_id)
    )
    if capability_id in _PREPARATION_CAPABILITIES:
        effective_request["out_dir"] = str(target_dir)
        # These application lifecycle settings stay in the saved request for
        # resume; the input preparer receives only its own request fields.
        for key in ("continue_on_error", "interval", "max_iterations", "download_when_complete"):
            effective_request.pop(key, None)
    elif capability_id in _BATCH_CAPABILITIES and run_dir is not None:
        effective_request["run_dir"] = str(target_dir)
    elif capability_id.startswith("reactionopt.") and run_dir is not None:
        effective_request["output_dir"] = str(target_dir)
    if capability_id == "exploration.round":
        effective_request["output_dir"] = str(target_dir)
        if reuse_existing:
            effective_request["resume"] = True

    manifest = catalog.get(capability_id).manifest
    if live and manifest.side_effect is SideEffectLevel.DESTRUCTIVE and not confirm:
        raise InvalidRequestError(f"{capability_id} requires --confirm before a live execution")

    store: RunStore | None = None
    trace: TraceStore | None = None
    plan: TaskPlan | None = None
    try:
        if capability_id not in _PREPARATION_CAPABILITIES:
            if not reuse_existing and (target_dir / "run.toml").is_file():
                raise InvalidRequestError(
                    f"run state already exists; use resume for continuation: {target_dir / 'run.toml'}"
                )
            store = open_or_create(
                target_dir,
                run_id=run_id,
                capability_id=capability_id,
                dry_run=dry_run,
            )
            copy_request(request_path, store.run_dir)
            store.update(execution={"dry_run": dry_run})
            trace = TraceStore(store.run_dir, run_id=run_id)
            trace.emit(
                "run.resumed" if reuse_existing else "run.started",
                capability_id=capability_id,
                payload={
                    "run_dir": str(store.run_dir),
                    "request_path": "request.toml",
                    "request_sha256": _file_hash(store.run_dir / "request.toml"),
                    "dry_run": dry_run,
                },
                status="started",
            )

        dispatcher = CapabilityDispatcher(catalog)
        ssh_capability = capability_id.startswith("rits.ssh.")
        bohr_capability = capability_id.startswith(("bohr.", "sar.", "rits.")) and not ssh_capability
        # Local preparation and pure planning may use Bohr-shaped request
        # models, but they do not need credentials or a live adapter.
        if live and manifest.requires_auth:
            if ssh_capability:
                dispatcher = dispatcher.with_rits_ssh()
            elif bohr_capability:
                dispatcher = dispatcher.with_bohr_cli(bohr_config)

        planning_context = ExecutionContext(
            run_id,
            workdir,
            dry_run,
            metadata=(
                {"run_dir": str(target_dir)}
                if capability_id in {"reactionopt.enumerate-da", "reactionopt.screen-substrates"}
                else {}
            ),
            trace_sink=trace,
        )
        plan = dispatcher.plan(capability_id, effective_request, planning_context)
        if store is not None:
            plan_path, plan_hash = _persist_plan(store.run_dir, plan)
            if trace is not None:
                trace.emit(
                    "plan.created",
                    capability_id=capability_id,
                    task_id=plan.task_id,
                    payload={
                        "path": str(plan_path.relative_to(store.run_dir)),
                        "plan_hash": plan_hash,
                    },
                    status="succeeded",
                )
                trace.emit(
                    "capability.started",
                    capability_id=capability_id,
                    task_id=plan.task_id,
                    payload={"plan_hash": plan_hash, "dry_run": dry_run},
                    status="started",
                )

        if live and capability_id in {
            "reaction-db.batch-import",
            "reaction-db.filter",
            "reaction-db.export-rits",
            "reaction-db.export-rxnresid",
        }:
            dispatcher = dispatcher.with_reaction_database()

        if capability_id in _PREPARATION_CAPABILITIES:
            # Staging requires an empty output directory, so run.toml is created
            # immediately after the local materialization succeeds.
            result = dispatcher.execute(
                capability_id,
                effective_request,
                planning_context,
                confirm=confirm,
                planned=plan,
            )
            target_dir = _run_directory_from_result(result, target_dir)
            store = open_or_create(
                target_dir,
                run_id=run_id,
                capability_id=capability_id,
                dry_run=dry_run,
            )
            copy_request(request_path, store.run_dir)
            trace = TraceStore(store.run_dir, run_id=run_id)
            trace.emit(
                "run.started",
                capability_id=capability_id,
                payload={
                    "run_dir": str(store.run_dir),
                    "request_path": "request.toml",
                    "request_sha256": _file_hash(store.run_dir / "request.toml"),
                    "dry_run": dry_run,
                },
                status="started",
            )
            if plan is not None:
                plan_path, plan_hash = _persist_plan(store.run_dir, plan)
                trace.emit(
                    "plan.created",
                    capability_id=capability_id,
                    task_id=plan.task_id,
                    payload={
                        "path": str(plan_path.relative_to(store.run_dir)),
                        "plan_hash": plan_hash,
                    },
                    status="succeeded",
                )
                trace.emit(
                    "capability.started",
                    capability_id=capability_id,
                    task_id=plan.task_id,
                    payload={"plan_hash": plan_hash, "dry_run": dry_run},
                    status="started",
                )
        else:
            result = dispatcher.execute(
                capability_id,
                effective_request,
                planning_context,
                confirm=confirm,
                planned=plan,
            )

        if trace is not None:
            trace.emit(
                "capability.completed",
                capability_id=capability_id,
                task_id=result.task_id,
                payload={"result": result.to_dict()},
                status=result.status.value,
            )
        assert store is not None
        copy_request(request_path, store.run_dir)
        record_result(store, capability_id, result)
        _record_trace_summary(store, trace)
        return result, store
    except Exception as exc:
        if trace is not None:
            try:
                trace.emit(
                    "capability.failed",
                    capability_id=capability_id,
                    task_id=plan.task_id if plan is not None else None,
                    payload={"error_type": type(exc).__name__, "error": str(exc)},
                    status="failed",
                )
                _record_trace_summary(store, trace)
            except Exception:
                pass
        _failure_state(
            store,
            capability_id=capability_id,
            catalog=catalog,
            dry_run=dry_run,
            error=exc,
        )
        raise


def _run_command(args: argparse.Namespace, catalog: CapabilityCatalog) -> int:
    request = load_request(args.request)
    run_id = _run_id_for(args.request, args.run_id)
    result, store = _execute_capability(
        args.capability_id,
        args.request,
        request,
        catalog=catalog,
        run_id=run_id,
        workdir=args.workdir,
        run_dir=args.run_dir,
        live=args.live,
        confirm=args.confirm,
        bohr_config=args.bohr_config,
        reuse_existing=False,
    )
    payload = result.to_dict()
    payload["run_dir"] = str(store.run_dir)
    payload["state_file"] = str(store.path)
    _json(payload, indent=2)
    return 0


def _resume_command(args: argparse.Namespace, catalog: CapabilityCatalog) -> int:
    store = RunStore.open(args.run_dir)
    capability_id, request = resume_request(store)
    request_path = store.run_dir / "request.toml"
    run_data = store.read()
    run_section = run_data.get("run", {})
    if not isinstance(run_section, dict):
        raise InvalidRequestError(f"run.toml [run] must be a table: {store.path}")
    result, updated = _execute_capability(
        capability_id,
        request_path,
        request,
        catalog=catalog,
        run_id=str(run_section["id"]),
        workdir=args.workdir,
        run_dir=store.run_dir,
        live=args.live,
        confirm=args.confirm,
        bohr_config=args.bohr_config,
        reuse_existing=True,
    )
    payload = result.to_dict()
    payload["run_dir"] = str(updated.run_dir)
    payload["state_file"] = str(updated.path)
    _json(payload, indent=2)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "intelligent-sampling-v2":
        from tricycle_sampling.v2.cli import execute as v2_execute

        _json(v2_execute(args), indent=2)
        return 0
    if args.command == "regression-trajectory":
        from tricycle_sampling.regression_prepare import prepare_trajectory
        from tricycle_sampling.regression_trajectory import (
            RegressionTrajectoryRequest,
            plan_trajectory,
        )

        trajectory_request = RegressionTrajectoryRequest.from_toml(args.request.resolve())
        if args.action == "plan":
            _json(plan_trajectory(trajectory_request), indent=2)
        else:
            if args.out_dir is None or args.group_config is None:
                raise InvalidRequestError("prepare requires --out-dir and --group-config")
            _json({"request": str(prepare_trajectory(
                trajectory_request, args.out_dir, group_config=args.group_config,
                group_name=args.job_group_name, max_run_time=args.max_run_time,
                wheelhouse=args.wheelhouse,
                training_timeout_seconds=args.training_timeout_seconds, cpu_threads=args.cpu_threads,
            ))}, indent=2)
        return 0
    if args.command == "regression-baseline":
        from tricycle_sampling.regression_round import (
            RegressionRoundRequest,
            plan_round,
        )

        regression_request = RegressionRoundRequest.from_toml(args.request.resolve())
        if args.action == "plan":
            _json(plan_round(regression_request), indent=2)
        elif args.action == "prepare":
            from tricycle_sampling.regression_prepare import prepare_round

            if args.out_dir is None or args.group_config is None:
                raise InvalidRequestError("prepare requires --out-dir and --group-config")
            if args.expected_plan_sha256 and plan_round(regression_request)["plan_sha256"] != args.expected_plan_sha256:
                raise InvalidRequestError("Regression round changed since planning")
            _json({"request": str(prepare_round(
                regression_request, args.out_dir, group_config=args.group_config,
                group_name=args.job_group_name, max_run_time=args.max_run_time,
                wheelhouse=args.wheelhouse,
                retain_checkpoint=args.retain_checkpoint,
                retain_diagnostics=args.retain_diagnostics, cpu_threads=args.cpu_threads,
            ))}, indent=2)
        return 0
    if args.command == "campaign":
        from .campaign_cli import campaign_command

        return campaign_command(args)

    if args.command == "plugins":
        for manifest in create_registry().manifests():
            _json(manifest.to_dict())
        return 0

    if args.command == "capabilities":
        for binding in create_capability_catalog().bindings():
            _json(binding.to_dict())
        return 0

    if args.command == "plan":
        registry = create_registry()
        context = ExecutionContext(
            run_id=args.run_id,
            workdir=args.workdir,
            dry_run=True,
        )
        request = load_request(args.request)
        plan = create_capability_catalog(registry).plan(args.capability_id, request, context)
        _json(plan.to_dict(), indent=2)
        return 0

    if args.command == "run":
        return _run_command(args, create_capability_catalog())

    if args.command == "inspect":
        store = RunStore.open(args.run_dir)
        state = store.read()
        run_section = state.get("run", {})
        trace_path = store.run_dir / "trace" / "events.jsonl"
        if isinstance(run_section, dict) and trace_path.is_file():
            trace = TraceStore(store.run_dir, run_id=str(run_section.get("id", "")))
            state["trace_verification"] = trace.verify().to_dict()
        _json(state, indent=2)
        return 0

    if args.command == "resume":
        return _resume_command(args, create_capability_catalog())

    return 2
