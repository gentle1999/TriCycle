"""Historical-label replay inputs and revealed-only v2 model snapshots.

The evaluator retains the original fixed GT reaction space. DPA monitoring labels
are purchased up front and held out of training until the final pool update.
This is a fixed-space accuracy experiment, not an unseen-substrate benchmark.
"""

from __future__ import annotations

import csv
import json
import math
import random
import tempfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

from tricycle_core.asset_store import put_file, put_tree, resolve_tree
from tricycle_core.io import file_sha256, write_delimited, write_json
from tricycle_sar.rxnresid import sampling_training_recipe
from tricycle_sar.sampling_runtime import stage, worker_launcher

from tricycle_sampling.experiment import reactant_structure_features
from tricycle_sampling.replay.worker import pair
from tricycle_sampling.trajectory_worker import NATIVE_COLUMNS

from .contracts import Cost, MonitorPath, Observation, Pair, Policy, Snapshot, record_hash, require
from .session import source_hashes

FEATURE_SCHEMA = {
    "name": "bounded-reactant-structure",
    "fields": ["heavy_atoms", "heteroatoms", "rings", "aromatic_atoms", "rotatable_bonds", "HBA"],
    "version": 1,
}


def read(path: Path) -> Any:
    from tricycle_core import record_io as rio

    return json.loads(rio.read_text(path))


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, data: list[dict[str, Any]]) -> None:
    write_delimited(path, NATIVE_COLUMNS, data)


def grouped(data: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in data:
        result[pair(row)].append(row)
    return result


def costs(path: Path, project: str, selected: set[str]) -> dict[str, float]:
    """Post-selection cost boundary, including zero-label and retry totals."""
    result = {}
    for row in rows(path):
        if row["project_id"] == project and row["pair_id"] in selected:
            require(row["pair_id"] not in result, "Duplicate pair cost")
            value = float(row["requested_total_core_hours"])
            require(math.isfinite(value) and value >= 0, "Invalid reported pair cost")
            result[row["pair_id"]] = value
    require(set(result) == selected, "Incomplete selected cost coverage")
    return result


def prepare(root: Path, request: dict[str, Any], policy: Policy) -> dict[str, Any]:
    """Freeze current training parameters and preserve reference source/initial sets."""
    require(
        set(request) - {"evaluate_gt", "training"}
        == {
            "reference_experiment",
            "input_cost_ledger",
            "input_cost_project_id",
            "experiment_id",
            "asset_store",
            "resource_allocation",
        },
        "Unexpected replay preparation fields",
    )
    evaluate_gt = request.get("evaluate_gt", True)
    require(type(evaluate_gt) is bool, "evaluate_gt must be a boolean")
    require(not root.exists(), "Use an empty new experiment directory")
    allocation = request["resource_allocation"]
    require(
        isinstance(allocation, dict) and set(allocation) == {"cpu_cores", "gpu_count"},
        "Explicit resource allocation required",
    )
    require(
        all(type(v) is int and v > 0 for v in allocation.values()),
        "Positive allocated CPU/GPU counts required",
    )
    reference_path = Path(request["reference_experiment"])
    reference = read(reference_path)
    private = resolve_tree(reference["asset_references"]["private"])
    assets = resolve_tree(reference["asset_references"]["assets"])
    for name, checksum in reference["private_hashes"].items():
        if name == "evaluation.csv" and not evaluate_gt:
            continue
        require(file_sha256(private / name) == checksum, "Reference private data changed")
    require(
        file_sha256(assets / "prior-structures.csv") == reference["prior_structures"]["sha256"],
        "Reference prior structures changed",
    )
    ledger_path = Path(request["input_cost_ledger"])
    require(file_sha256(ledger_path) == policy.input_cost_ledger_sha256, "Cost ledger differs")
    require(
        request["input_cost_project_id"] == policy.input_cost_project_id, "Cost project differs"
    )
    require(policy.label_quality == "DPA", "Replay feedback quality must be DPA")
    prior = grouped(rows(assets / "prior-structures.csv"))
    identities = sorted(prior)
    structures = {}
    for identifier, data in prior.items():
        features = reactant_structure_features(data[0]["rxn_smiles"])
        structures[identifier] = {
            "pair_id": identifier,
            "features": features,
            "region": "rings-" + str(round(features[2] * 10)),
            "path_count": len(data),
        }
    require(policy.feature_schema_sha256 == record_hash(FEATURE_SCHEMA), "Feature schema differs")
    target_space = (
        reference["evaluation_sha256"] if evaluate_gt else reference["prior_structures"]["sha256"]
    )
    require(policy.target_space_sha256 == target_space, "Target space differs")
    require(policy.sar_method_sha256 == record_hash(reference["sar_backend"]), "SAR method differs")
    root.mkdir(parents=True)
    store = Path(request["asset_store"])
    with tempfile.TemporaryDirectory(prefix="tricycle-v2-assets-") as tmp:
        bundle = Path(tmp)
        backend = stage(bundle)
        require(backend == reference["sar_backend"], "Current SAR backend differs from reference")
        require(
            all(
                reference["bohr"][key] == backend["environment"][key]
                for key in ("image", "machine_type")
            ),
            "Reference Bohr resources differ from the SAR backend",
        )
        (bundle / "sar-run.sh").write_text(worker_launcher(module="tricycle_sampling.v2.worker"))
        # Wrap the shared initializer without changing its environment or training semantics.
        (bundle / "run.sh").write_text("""#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
started=$(date +%s)
bash sar-run.sh "$1"
result=$?
ended=$(date +%s)
mkdir -p outputs/round
printf '{"wall_seconds":%s,"exit_code":%s}\\n' "$((ended-started))" "$result" > outputs/round/platform-time.json
exit "$result"
""")
        asset_ref = put_tree(bundle, store)
        asset_hashes = {
            p.relative_to(bundle).as_posix(): file_sha256(p)
            for p in bundle.rglob("*")
            if p.is_file()
        }
    config = {
        "schema": "tricycle.intelligent-v2-replay/v1",
        "experiment_id": request["experiment_id"],
        "reference_experiment": str(reference_path),
        "reference_sha256": file_sha256(reference_path),
        "asset_store": str(store),
        "assets": asset_ref,
        "assets_hashes": asset_hashes,
        "data_files": {
            name: put_file(path, store)
            for name, path in {
                "labels.csv": private / "project-labels.csv",
                "prior.csv": assets / "prior-structures.csv",
                **({"evaluation.csv": private / "evaluation.csv"} if evaluate_gt else {}),
                "costs.csv": ledger_path,
            }.items()
        },
        "data_paths": {
            "labels": str(private / "project-labels.csv"),
            "prior": str(assets / "prior-structures.csv"),
            **({"evaluation": str(private / "evaluation.csv")} if evaluate_gt else {}),
            "costs": str(ledger_path),
        },
        "sar_backend": backend,
        "source_revision": reference["source_revision"],
        "training": sampling_training_recipe(request.get("training")),
        "reference_training": reference["training"],
        "fixed_seed": reference["fixed_seed"],
        "bohr": {k: v for k, v in reference["bohr"].items() if k != "shared_group_dir"},
        "source_hashes": source_hashes(),
        "shared_controller_hashes": reference["controller_hashes"],
        "policy": asdict(policy),
        "seeds": list(range(5)),
        "cpu_cores": request["resource_allocation"]["cpu_cores"],
        "gpu_count": request["resource_allocation"]["gpu_count"],
        "feedback_quality": "DPA",
        "resource_coverage": "Historical chemistry CPU from the input-pair ledger; allocated CPU/GPU for SAR execution; measured local decision CPU. Historical chemistry GPU and monetary tariffs are unavailable.",
        "gt_role": "optional offline evaluation only; never required for acquisition feedback",
        "evaluate_gt": evaluate_gt,
        "monitor_design": "Uniform pair draw without replacement, seed 42 + trajectory seed, excluding the original initial set; failed monitor attempts remain paid and revealed",
        "feature_schema": FEATURE_SCHEMA,
    }
    config["bohr"]["job_group_name"] = request["experiment_id"]
    # Selection is committed using structures only, before labels or numeric costs are read.
    plans = []
    for seed in config["seeds"]:
        reference_state = read(reference_path.parent / f"seed-{seed:02d}" / "state.json")
        # State may have advanced: the immutable first reveal supplies the original initial batch.
        from tricycle_core import record_io as rio

        initial_path = reference_path.parent / f"seed-{seed:02d}" / "round-0000" / "reveal.json"
        if rio.exists(initial_path):
            initial_ids = json.loads(rio.read_text(initial_path))["selected_ids"]
        else:
            require(reference_state["round"] == 0, "Original initial set unavailable")
            initial_ids = reference_state["selected_ids"]
        require(
            len(initial_ids) == 40 and len(set(initial_ids)) == 40,
            "Reference initial set must have 40 pairs",
        )
        available = sorted(set(identities) - set(initial_ids))
        monitor_ids = random.Random(42 + seed).sample(
            available, min(policy.monitor_min_groups, len(available))
        )
        plans.append({"seed": seed, "initial_ids": initial_ids, "monitor_attempt_ids": monitor_ids})
    write_json(root / "selection-plan.json", plans)
    # The replay oracle is used only after the immutable initial acquisition plan.
    labels = grouped(rows(private / "project-labels.csv"))
    for plan in plans:
        monitor_valid = [i for i in plan["monitor_attempt_ids"] if labels.get(i)]
        failed = sorted(set(plan["monitor_attempt_ids"]) - set(monitor_valid))
        paid = set(plan["initial_ids"]) | set(plan["monitor_attempt_ids"])
        revealed = costs(ledger_path, policy.input_cost_project_id, paid)
        seed_dir = root / f"seed-{plan['seed']:02d}"
        seed_dir.mkdir()
        state = {
            **plan,
            "round": 0,
            "phase": "prepare",
            "monitor_ids": monitor_valid,
            "selected_ids": [*plan["initial_ids"], *failed],
            "new_ids": plan["initial_ids"],
            "initial_costs": revealed,
            "sampling_ids": sorted(set(identities) - set(monitor_valid)),
            "structures": structures,
        }
        write_json(seed_dir / "state.json", state)
    write_json(root / "experiment.json", config)
    write_json(root / "experiment-hash.json", {"sha256": file_sha256(root / "experiment.json")})
    return config


def verify(root: Path) -> dict[str, Any]:
    config = read(root / "experiment.json")
    require(
        file_sha256(root / "experiment.json") == read(root / "experiment-hash.json")["sha256"],
        "Frozen experiment changed",
    )
    require(config["source_hashes"] == source_hashes(), "V2 source changed after preparation")
    from tricycle_sampling.replay import campaign as shared

    for name, checksum in config["shared_controller_hashes"].items():
        require(
            file_sha256(Path(shared.__file__).parents[1] / name) == checksum,
            "Shared controller dependency changed",
        )
    for key, filename in [
        ("labels", "labels.csv"),
        ("prior", "prior.csv"),
        ("evaluation", "evaluation.csv"),
        ("costs", "costs.csv"),
    ]:
        if key == "evaluation" and not config["evaluate_gt"]:
            continue
        require(
            file_sha256(Path(config["data_paths"][key]))
            == config["data_files"][filename]["sha256"],
            "Frozen data changed",
        )
    return config


def stage_round(root: Path, state: dict[str, Any], config: dict[str, Any]) -> Path:
    current = root / f"seed-{state['seed']:02d}" / f"round-{state['round']:04d}"
    current.mkdir(exist_ok=True)
    if (current / "input-assets.json").exists():
        from tricycle_sampling.replay.inputs import verify_inputs

        verify_inputs(current)
        return current
    selected = set(state["selected_ids"])
    remaining = set(state["sampling_ids"]) - selected
    all_labels = rows(Path(config["data_paths"]["labels"]))
    final = not remaining
    training_ids = selected | (set(state["monitor_ids"]) if final else set())
    training = [r for r in all_labels if pair(r) in training_ids]
    monitor = [r for r in all_labels if pair(r) in state["monitor_ids"]]
    candidates = [r for r in rows(Path(config["data_paths"]["prior"])) if pair(r) in remaining]
    new_labels = [r for r in all_labels if pair(r) in state["new_ids"]]
    reuse = bool(state["round"] and not new_labels and not final)
    files = {
        "evaluation.csv": config["data_files"]["evaluation.csv"]
    } if config["evaluate_gt"] else {}
    if state["round"]:
        previous = current.parent / f"round-{state['round'] - 1:04d}" / "result/checkpoint.pt"
        report = read(previous.parent / "worker-report.json")
        require(
            file_sha256(previous) == report["outputs"]["checkpoint.pt"],
            "Previous checkpoint changed",
        )
        files["previous.pt"] = put_file(previous, Path(config["asset_store"]))
        if reuse:
            for name in (
                "candidate-predictions.csv",
                "monitor-predictions.csv",
                *(("evaluation-predictions.csv",) if config["evaluate_gt"] else ()),
            ):
                source = previous.parent / name
                require(
                    file_sha256(source) == report["outputs"][name], "Previous predictions changed"
                )
                files["previous-" + name] = put_file(source, Path(config["asset_store"]))
    with tempfile.TemporaryDirectory(prefix="tricycle-v2-round-") as tmp:
        bundle = Path(tmp)
        for name, data in [
            ("training.csv", training),
            ("monitor.csv", monitor),
            ("candidates.csv", candidates),
        ]:
            write_rows(bundle / name, data)
        request = {
            "schema": "tricycle.intelligent-v2-sar-round/v1",
            "round_index": state["round"],
            "training": config["training"],
            "sar_backend": config["sar_backend"],
            "source_revision": config["source_revision"],
            "reuse_checkpoint": reuse,
            "need_decision": bool(remaining),
            "final_monitor_release": final,
            "input_hashes": {
                **config["assets_hashes"],
                **{k: v["sha256"] for k, v in files.items()},
                **{p.name: file_sha256(p) for p in bundle.iterdir()},
            },
        }
        write_json(bundle / "request.json", request)
        manifest = {
            "schema": "tricycle.asset-input/v1",
            "trees": [config["assets"], put_tree(bundle, Path(config["asset_store"]))],
            "files": files,
        }
        write_json(current / "input-assets.json", manifest)
        write_json(
            current / "input-assets-hash.json",
            {"sha256": file_sha256(current / "input-assets.json")},
        )
        write_json(
            current / "input-hashes.json", {p.name: file_sha256(p) for p in bundle.iterdir()}
        )
    write_json(
        current / "reveal.json",
        {
            "selected_ids": sorted(selected),
            "new_ids": state["new_ids"],
            "monitor_ids": state["monitor_ids"],
            "final_monitor_release": final,
        },
    )
    return current


def snapshot(result: Path, state: dict[str, Any], policy: Policy) -> Snapshot:
    remaining = set(state["sampling_ids"]) - set(state["selected_ids"])
    predictions = grouped(rows(result / "candidate-predictions.csv")) if remaining else {}
    require(set(predictions) == remaining, "Candidate prediction coverage differs")
    candidates = []
    for identifier, data in sorted(predictions.items()):
        candidates.append(
            Pair(
                **{
                    **state["structures"][identifier],
                    "features": tuple(state["structures"][identifier]["features"]),
                },
                prediction=mean(float(r["prediction"]) for r in data),
                epistemic_sd=math.sqrt(mean(float(r["epistemic_variance"]) for r in data)),
                aleatoric_sd=math.sqrt(mean(float(r["aleatoric_variance"]) for r in data)),
            )
        )
    monitor = tuple(
        MonitorPath(
            pair(r),
            r["path_id"],
            tuple(state["structures"][pair(r)]["features"]),
            float(r["target"]),
            float(r["prediction"]),
        )
        for r in rows(result / "monitor-predictions.csv")
    )
    return Snapshot(
        file_sha256(result / "checkpoint.pt"),
        policy.target_space_sha256,
        policy.sar_method_sha256,
        policy.calculation_protocol_sha256,
        policy.feature_schema_sha256,
        policy.label_quality,
        tuple(candidates),
        monitor,
    )


def historical_observations(
    identifiers: list[str], state: dict[str, Any], config: dict[str, Any], before: Snapshot | None
) -> list[dict[str, Any]]:
    actual = costs(
        Path(config["data_paths"]["costs"]),
        config["policy"]["input_cost_project_id"],
        set(identifiers),
    )
    labels = grouped(rows(Path(config["data_paths"]["labels"])))
    candidates = {p.pair_id: p for p in before.candidates} if before else {}
    result = []
    for identifier in identifiers:
        p = candidates.get(identifier)
        if p is None:
            p = Pair(
                **{
                    **state["structures"][identifier],
                    "features": tuple(state["structures"][identifier]["features"]),
                },
                prediction=0,
                epistemic_sd=0,
                aleatoric_sd=0,
            )
        result.append(
            asdict(Observation(p, Cost(actual[identifier], 0, 0), len(labels.get(identifier, []))))
        )
    return result
