"""Inject literature round kernels into the shared SAR/Bohr submission lifecycle."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from tricycle_core.toml import dump_toml
from tricycle_sar.delivery import freeze
from tricycle_sar.submission import bundle_hashes, write_bohr_request
from tricycle_sar.training import protocol, stage_protocol_bundle

from .protocols import REGRESSION_MODELS
from .regression_round import RegressionRoundRequest, plan_round

if TYPE_CHECKING:
    from .regression_trajectory import RegressionTrajectoryRequest

def prepare_round(
    request: RegressionRoundRequest, output: Path, *, group_config: Path,
    group_name: str | None = None, max_run_time: str = "120",
    asset_store: Path | None = None,
    wheelhouse: Path | None = None,
    retain_checkpoint: bool = False,
    retain_diagnostics: bool = False,
    cpu_threads: int | None = None,
) -> Path:
    """Prepare immutable inputs and a normal bohr-*.toml; never submit."""
    return _prepare(request, output, group_config=group_config, group_name=group_name,
                    max_run_time=max_run_time, asset_store=asset_store, wheelhouse=wheelhouse,
                    retain_checkpoint=retain_checkpoint, retain_diagnostics=retain_diagnostics,
                    cpu_threads=cpu_threads)


def prepare_trajectory(
    request: RegressionTrajectoryRequest, output: Path, *, group_config: Path,
    group_name: str | None = None, max_run_time: str = "120",
    asset_store: Path | None = None, wheelhouse: Path | None = None,
    training_timeout_seconds: int | None = None,
    cpu_threads: int | None = None,
) -> Path:
    from .regression_trajectory import plan_trajectory

    plan_trajectory(request)
    base = RegressionRoundRequest.from_toml(Path(request.round_request))
    return _prepare(base, output, group_config=group_config, group_name=group_name,
                    max_run_time=max_run_time, asset_store=asset_store, wheelhouse=wheelhouse,
                    trajectory=request, training_timeout_seconds=training_timeout_seconds,
                    cpu_threads=cpu_threads)


def _prepare(
    request: RegressionRoundRequest, output: Path, *, group_config: Path,
    group_name: str | None, max_run_time: str, asset_store: Path | None,
    wheelhouse: Path | None, retain_checkpoint: bool = False,
    retain_diagnostics: bool = False, trajectory: RegressionTrajectoryRequest | None = None,
    training_timeout_seconds: int | None = None,
    cpu_threads: int | None = None,
) -> Path:
    if training_timeout_seconds is not None and (
        type(training_timeout_seconds) is not int or training_timeout_seconds <= 0
    ):
        raise ValueError("training_timeout_seconds must be a positive integer")
    if cpu_threads is not None and (type(cpu_threads) is not int or cpu_threads <= 0):
        raise ValueError("cpu_threads must be a positive integer")
    plan = plan_round(request)
    if type(retain_checkpoint) is not bool or type(retain_diagnostics) is not bool:
        raise ValueError("Result retention options must be booleans")
    model = REGRESSION_MODELS[request.strategy]
    if model == "bee" and request.model.get("device", "cpu") != "cuda":
        raise ValueError("The BEE Bohr backend requires explicit device='cuda'")
    if model == "chemprop_cgr_ensemble" and request.model.get("device", "cuda") != "cuda":
        raise ValueError("The Chemprop Bohr backend requires device='cuda'")
    wheels = sorted(wheelhouse.glob("*.whl")) if wheelhouse is not None else []
    if wheelhouse is not None and (
        not wheels or any(path.is_symlink() or not path.is_file() for path in wheels)
    ):
        raise ValueError("Wheelhouse must contain regular wheel files")
    output = output.resolve()
    if output.exists():
        raise ValueError("Bohr preparation requires a new directory")
    record, _ = protocol(model)
    output.mkdir(parents=True)
    bundle = output / record["bundle_name"]
    bundle.mkdir()
    stage_protocol_bundle(model, bundle)
    if wheels:
        wheel_target = bundle / "assets/wheels"
        wheel_target.mkdir(parents=True)
        for path in wheels:
            shutil.copyfile(path, wheel_target / path.name)
    # Caller-owned acquisition source; SAR depends only on its own model code.
    source = Path(__file__).parent
    target = bundle / "runtime/tricycle_sampling"
    for path in source.rglob("*"):
        if path.is_file() and (path.suffix == ".py" or path.name == "py.typed") and "__pycache__" not in path.parts:
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
    data = asdict(request)
    inputs = bundle / "inputs"
    inputs.mkdir()
    for name in ("revealed_csv", "pool_csv", "substrates_csv", "descriptors_csv", "enrichment_json"):
        if data[name]:
            destination = inputs / (name + Path(data[name]).suffix)
            shutil.copyfile(data[name], destination)
            data[name] = destination.relative_to(bundle).as_posix()
    if model == "bee":
        assets = bundle / "assets/bee"
        assets.mkdir(parents=True)
        for name in ("config.json", "vocab.txt", "pytorch_model.bin"):
            shutil.copyfile(Path(request.model["assets"]) / name, assets / name)
        data["model"]["assets"] = "assets/bee"
    dump_toml(bundle / "round.toml", data)
    if trajectory is not None:
        trajectory_data = asdict(trajectory)
        if trajectory_data["sampling_seed"] is None:
            del trajectory_data["sampling_seed"]
        trajectory_data["round_request"] = "round.toml"
        for key in ("oracle_csv", "evaluation_csv", "costs_csv", "candidates_csv", "initial_pairs_csv"):
            if not trajectory_data[key]:
                continue
            destination = inputs / (key + ".csv")
            shutil.copyfile(trajectory_data[key], destination)
            trajectory_data[key] = destination.relative_to(bundle).as_posix()
        dump_toml(bundle / "trajectory.toml", trajectory_data)
    (output / "round-plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    hashes = {
        f"{bundle.name}/{row['path']}": row["sha256"] for row in bundle_hashes(bundle)
    }
    request_path = write_bohr_request(
        model, output, bundle,
        task_defaults={
            "model": model, "environment_model": "chemprop" if model == "chemprop_cgr_ensemble" else model, "fold": 0,
            "accelerator": "cuda" if model in {"bee", "chemprop_cgr_ensemble"} else "cpu",
            "round_module": "tricycle_sampling.regression_trajectory" if trajectory else "tricycle_sampling.regression_round",
            "round_request": "trajectory.toml" if trajectory else "round.toml",
            "round_output": "round-output",
            **({"round_output_kind": "trajectory"} if trajectory else {}),
            "retain_checkpoint": retain_checkpoint, "retain_diagnostics": retain_diagnostics,
            **({"training_timeout_seconds": training_timeout_seconds}
               if training_timeout_seconds is not None else {}),
            **({"cpu_threads": cpu_threads} if cpu_threads is not None else {}),
            "input_hashes": hashes,
            **({"source_sha256": next(
                entry["sha256"] for entry in record["files"]
                if entry["path"] == "common/chemprop.tar.gz"
            )} if model == "chemprop_cgr_ensemble" else {}),
            **({"wheelhouse": "assets/wheels"} if wheels else {}),
        },
        task_specs=[{"name": request.strategy}],
        workers=1, job_prefix=request.strategy, max_run_time=max_run_time,
        filename="bohr-round.toml", group_config=group_config, group_name=group_name,
    )
    freeze(output, (bundle, output / "protocol-runtime"), store=asset_store)
    return request_path
