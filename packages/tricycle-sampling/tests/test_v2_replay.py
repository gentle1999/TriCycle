"""Replay isolation, full-pool continuation and actual worker contract checks."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest
from test_intelligent_v2 import policy
from tricycle_core.io import file_sha256, write_json
from tricycle_sampling.v2 import campaign, replay, worker
from tricycle_sampling.v2.contracts import Cost, Observation
from tricycle_sampling.v2.session import status


def native(identifier, target=1):
    left, right = identifier.split("+")
    return {
        "path_id": identifier + "-path",
        "ene_id": left,
        "diene_id": right,
        "source_mapped_reaction_id": identifier,
        "source_row_index": "0",
        "rxn_smiles": "C=C.C=CC=C>>C1=CCCCC1",
        "G_T_activate": target,
        "prod_id": "0",
    }


def prediction(identifier, target=1, value=0):
    return {
        **native(identifier, target),
        "target": target,
        "prediction": value,
        "epistemic_variance": 0.01,
        "aleatoric_variance": 0.001,
        "predictive_variance": 0.011,
    }


def write_predictions(path, data):
    from tricycle_core.io import write_delimited

    write_delimited(path, list(data[0]), data)


def test_prepare_and_stage_without_gt_only_delivers_acquired_labels(tmp_path, monkeypatch):
    from tricycle_sampling.replay.inputs import input_file
    from tricycle_sampling.v2.contracts import record_hash

    private, assets = tmp_path / "private", tmp_path / "assets"
    private.mkdir()
    assets.mkdir()
    ids = [f"{i:012d}+{i:012d}" for i in range(60)]
    replay.write_rows(private / "project-labels.csv", [native(i) for i in ids])
    replay.write_rows(assets / "prior-structures.csv", [native(i, "") for i in ids])
    ledger = tmp_path / "costs.csv"
    ledger.write_text("project_id,pair_id,requested_total_core_hours\n" +
                      "".join(f"test-project,{i},10\n" for i in ids))
    backend = {"environment": {"image": "test-image", "machine_type": "test-machine"}}
    reference_root = tmp_path / "reference"
    reference_root.mkdir()
    for seed in range(5):
        seed_dir = reference_root / f"seed-{seed:02d}"
        seed_dir.mkdir()
        write_json(seed_dir / "state.json", {"round": 0, "selected_ids": ids[:40]})
    reference = {
        "asset_references": {"private": private, "assets": assets},
        "private_hashes": {
            "project-labels.csv": file_sha256(private / "project-labels.csv"),
            # The optional GT file deliberately does not exist.
            "evaluation.csv": "f" * 64,
        },
        "prior_structures": {"sha256": file_sha256(assets / "prior-structures.csv")},
        "sar_backend": backend, "bohr": backend["environment"],
        "source_revision": "test", "training": {}, "fixed_seed": 42,
        "controller_hashes": {},
    }
    reference["asset_references"] = {k: str(v) for k, v in reference["asset_references"].items()}
    write_json(reference_root / "experiment.json", reference)
    monkeypatch.setattr(replay, "resolve_tree", lambda p: private if p == str(private) else assets)
    monkeypatch.setattr(replay, "stage", lambda p: backend)
    monkeypatch.setattr(replay, "reactant_structure_features", lambda s: [0.1] * 6)
    p = replace(policy(), label_quality="DPA", input_cost_ledger_sha256=file_sha256(ledger),
                feature_schema_sha256=record_hash(replay.FEATURE_SCHEMA),
                target_space_sha256=file_sha256(assets / "prior-structures.csv"),
                sar_method_sha256=record_hash(backend))
    root = tmp_path / "new-run"
    config = replay.prepare(root, {
        "reference_experiment": str(reference_root / "experiment.json"),
        "input_cost_ledger": str(ledger), "input_cost_project_id": "test-project",
        "experiment_id": "no-gt", "asset_store": str(tmp_path / "store"),
        "resource_allocation": {"cpu_cores": 1, "gpu_count": 1}, "evaluate_gt": False,
    }, p)
    from tricycle_sar.rxnresid import sampling_training_recipe
    assert config['training'] == sampling_training_recipe()
    assert config['reference_training'] == reference['training']
    assert "evaluation" not in config["data_paths"]
    assert "evaluation.csv" not in config["data_files"]
    replay.verify(root)
    state = replay.read(root / "seed-00/state.json")
    current = replay.stage_round(root, state, config)
    request = replay.read(input_file(current, "request.json"))
    assert request['training'] == config['training']
    assert "evaluation.csv" not in request["input_hashes"]
    training = replay.rows(input_file(current, "training.csv"))
    monitor = replay.rows(input_file(current, "monitor.csv"))
    assert {replay.pair(r) for r in training} == set(ids[:40])
    assert {replay.pair(r) for r in monitor} == set(state["monitor_ids"])
    assert {replay.pair(r) for r in training + monitor} <= set(state["initial_costs"])
    assert all(not r["G_T_activate"] for r in replay.rows(input_file(current, "candidates.csv")))


@pytest.mark.parametrize("batch_size", [1, 2, 40])
@pytest.mark.parametrize("evaluate_gt", [False, True])
def test_replay_complete_pool_paid_monitor_no_gt_feedback_and_exact_accounting(
    tmp_path, batch_size, evaluate_gt
):
    ids = [f"{i:012d}+{i:012d}" for i in range(5)]
    sampling, monitors = ids[:3], ids[3:]
    p = policy(batch_size=batch_size, min_efficiency=100)
    structures = {
        i: {"pair_id": i, "features": [n / 5], "region": "r", "path_count": 1}
        for n, i in enumerate(ids)
    }
    labels = tmp_path / "labels.csv"
    replay.write_rows(labels, [native(i) for i in ids])
    costs = tmp_path / "costs.csv"
    costs.write_text(
        "project_id,pair_id,requested_total_core_hours\n"
        + "".join(f"test-project,{i},10\n" for i in ids)
    )
    config = {
        "policy": asdict(p),
        "data_paths": {"labels": str(labels), "costs": str(costs)},
        "cpu_cores": 6,
        "gpu_count": 1,
        "evaluate_gt": evaluate_gt,
    }
    state = {
        "seed": 0,
        "round": 0,
        "phase": "download",
        "selected_ids": sampling[:1],
        "new_ids": sampling[:1],
        "monitor_ids": monitors,
        "sampling_ids": sampling,
        "initial_costs": {i: 10 for i in [*sampling[:1], *monitors]},
        "structures": structures,
    }
    seed_dir = tmp_path / "seed-00"
    seed_dir.mkdir()
    checkpoints = 1 + (len(sampling) - 1 + batch_size - 1) // batch_size
    for round_index in range(checkpoints):
        current = seed_dir / f"round-{round_index:04d}"
        result = current / "result"
        result.mkdir(parents=True)
        (result / "checkpoint.pt").write_text(str(round_index))
        remaining = sorted(set(sampling) - set(state["selected_ids"]))
        if remaining:
            write_predictions(
                result / "candidate-predictions.csv", [prediction(i) for i in remaining]
            )
        write_predictions(
            result / "monitor-predictions.csv",
            [prediction(i, value=round_index / 10) for i in monitors],
        )
        write_json(result / "worker-report.json", {"update_status": "completed"})
        write_json(result / "platform-time.json", {"wall_seconds": 60, "exit_code": 0})
        # Deliberately extreme/changing GT values cannot control any decision.
        if evaluate_gt:
            write_json(result / "evaluation.json", {"mae": 1e9 if round_index == 0 else 0})
        attempted = len(state["selected_ids"]) + len(monitors)
        state = campaign.consume(tmp_path, state, config, result)
        if state["phase"] != "complete":
            assert len(state["new_ids"]) == min(batch_size, len(remaining))
        point = replay.read(current / "trajectory-point.json")
        assert point["sampling_cpu_core_hours"] == 10 * attempted
        assert ("gt_mae" in point) == evaluate_gt
    assert state["phase"] == "complete"
    settled = status(seed_dir / "controller")
    assert len(settled["history"]) == 3
    assert settled["spent"]["cpu_core_hours"] >= 50 + 0.1 * checkpoints - 1e-9
    assert settled["spent"]["gpu_hours"] == pytest.approx(checkpoints / 60)
    assert len(settled["charge_ids"]) == len(set(settled["charge_ids"]))
    assert replay.read(seed_dir / f"round-{checkpoints - 1:04d}/action.json")[
        "release_monitor_labels"
    ]


@pytest.mark.parametrize("evaluate_gt", [False, True])
def test_worker_uses_shared_fit_and_separates_gt_from_monitor(tmp_path, monkeypatch, evaluate_gt):
    identifiers = [
        "000000000001+000000000001",
        "000000000002+000000000002",
        "000000000003+000000000003",
    ]
    paths = {
        "training.csv": [native(identifiers[0])],
        "monitor.csv": [native(identifiers[1])],
        "candidates.csv": [native(identifiers[2], 0)],
        "evaluation.csv": [native(identifiers[2], 1e9)],
    }
    if not evaluate_gt:
        paths.pop("evaluation.csv")
    for name, data in paths.items():
        replay.write_rows(tmp_path / name, data)
    recipe = {"epochs": 300, "batch_size_paths": 512, "device": "auto"}
    request = {
        "input_hashes": {name: file_sha256(tmp_path / name) for name in paths},
        "sar_backend": {"source_revision": "test"},
        "source_revision": "test",
        "round_index": 0,
        "reuse_checkpoint": False,
        "need_decision": True,
        "final_monitor_release": False,
        "training": recipe,
    }
    write_json(tmp_path / "request.json", request)
    calls = []

    def fit(data, out, training, previous):
        assert training == recipe and previous is None
        assert data.name == "training.csv"
        calls.append(data.name)
        out.mkdir(parents=True)
        checkpoint = out / "model.pt"
        checkpoint.write_bytes(b"model")
        return checkpoint

    def predict(checkpoint, data, out, training):
        calls.append(data.name)
        predicted = [
            prediction(replay.pair(r), float(r["G_T_activate"])) for r in replay.rows(data)
        ]
        write_predictions(out, predicted)
        return predicted

    monkeypatch.setattr(worker.baseline, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "fit", fit)
    monkeypatch.setattr(worker, "predict", predict)
    monkeypatch.setattr(worker, "verify", lambda *a: None)
    monkeypatch.setattr(worker, "publish_training_results", lambda *a: None)
    monkeypatch.chdir(tmp_path)
    worker.run(tmp_path / "request.json")
    assert calls == ["training.csv", "candidates.csv", "monitor.csv"] + (
        ["evaluation.csv"] if evaluate_gt else []
    )
    assert replay.read(tmp_path / "outputs/round/monitor-metrics.json")["mae"] == 1
    if evaluate_gt:
        assert replay.read(tmp_path / "outputs/round/evaluation.json")["mae"] == 1e9
    else:
        assert not (tmp_path / "outputs/round/evaluation.json").exists()
    report = replay.read(tmp_path / "outputs/round/worker-report.json")
    assert report["request_sha256"] == file_sha256(tmp_path / "request.json")
    assert report["outputs"]["checkpoint.pt"] == file_sha256(
        tmp_path / "outputs/round/checkpoint.pt"
    )


def test_actual_label_yield_may_exceed_prior_enumeration():
    from test_intelligent_v2 import snapshot

    p = snapshot().candidates[0]
    observation = Observation(p, Cost(1, 0, 0), p.path_count + 2)
    assert observation.valid_paths > p.path_count


def test_failed_sampling_attempt_is_paid_and_excluded_from_training(tmp_path):
    identifier = "000000000001+000000000002"
    labels = tmp_path / "labels.csv"
    replay.write_rows(labels, [])
    costs = tmp_path / "costs.csv"
    costs.write_text(
        f"project_id,pair_id,requested_total_core_hours,requested_cost_status\ntest-project,{identifier},17,incomplete\n"
    )
    state = {
        "structures": {
            identifier: {"pair_id": identifier, "features": [0.1], "region": "r", "path_count": 2}
        }
    }
    config = {
        "policy": asdict(policy()),
        "data_paths": {"labels": str(labels), "costs": str(costs)},
    }
    observations = replay.historical_observations([identifier], state, config, None)
    assert observations[0]["valid_paths"] == 0
    assert observations[0]["cost"]["cpu_core_hours"] == 17


@pytest.mark.parametrize("evaluate_gt", [False, True])
def test_zero_label_worker_reuses_predictions_without_new_model_noise(tmp_path, monkeypatch, evaluate_gt):
    identifiers = [f"{i:012d}+{i:012d}" for i in range(1, 4)]
    (tmp_path / "previous.pt").write_bytes(b"unchanged-model")
    replay.write_rows(tmp_path / "candidates.csv", [native(identifiers[1], 0)])
    replay.write_rows(tmp_path / "monitor.csv", [native(identifiers[2])])
    replay.write_rows(tmp_path / "evaluation.csv", [native(identifiers[1], 999)])
    for name, data in [
        ("candidate-predictions.csv", [prediction(i, value=0.3) for i in identifiers[:2]]),
        ("monitor-predictions.csv", [prediction(identifiers[2], value=0.4)]),
        ("evaluation-predictions.csv", [prediction(identifiers[1], target=999, value=0.3)]),
    ]:
        write_predictions(tmp_path / ("previous-" + name), data)
    if not evaluate_gt:
        (tmp_path / "evaluation.csv").unlink()
        (tmp_path / "previous-evaluation-predictions.csv").unlink()
    request = {
        "input_hashes": {p.name: file_sha256(p) for p in tmp_path.iterdir()},
        "sar_backend": {"source_revision": "test"},
        "source_revision": "test",
        "round_index": 2,
        "reuse_checkpoint": True,
        "need_decision": True,
        "final_monitor_release": False,
        "training": {},
    }
    write_json(tmp_path / "request.json", request)
    monkeypatch.setattr(worker, "verify", lambda *a: None)
    monkeypatch.setattr(worker, "publish_training_results", lambda *a: None)
    monkeypatch.setattr(worker.baseline, "ROOT", tmp_path)

    def unexpected(*args):
        raise AssertionError("No retraining or inference is needed without new labels")

    monkeypatch.setattr(worker, "fit", unexpected)
    monkeypatch.setattr(worker, "predict", unexpected)
    monkeypatch.chdir(tmp_path)
    worker.run(tmp_path / "request.json")
    output = tmp_path / "outputs/round"
    assert file_sha256(output / "monitor-predictions.csv") == file_sha256(
        tmp_path / "previous-monitor-predictions.csv"
    )
    assert file_sha256(output / "checkpoint.pt") == file_sha256(tmp_path / "previous.pt")
    assert [replay.pair(r) for r in replay.rows(output / "candidate-predictions.csv")] == [
        identifiers[1]
    ]
