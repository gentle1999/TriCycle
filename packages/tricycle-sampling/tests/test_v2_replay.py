"""Replay isolation, full-pool continuation and actual worker contract checks."""

from __future__ import annotations

from dataclasses import asdict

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


def test_replay_complete_pool_paid_monitor_no_gt_feedback_and_exact_accounting(tmp_path):
    ids = [f"{i:012d}+{i:012d}" for i in range(5)]
    sampling, monitors = ids[:3], ids[3:]
    p = policy(min_efficiency=100)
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
    for round_index in range(3):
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
        write_json(result / "evaluation.json", {"mae": 1e9 if round_index == 0 else 0})
        state = campaign.consume(tmp_path, state, config, result)
        point = replay.read(current / "trajectory-point.json")
        assert point["sampling_cpu_core_hours"] == 10 * (round_index + 3)
    assert state["phase"] == "complete"
    settled = status(seed_dir / "controller")
    assert len(settled["history"]) == 3
    assert settled["spent"]["cpu_core_hours"] >= 50.3
    assert settled["spent"]["gpu_hours"] == pytest.approx(0.05)
    assert len(settled["charge_ids"]) == len(set(settled["charge_ids"]))
    assert replay.read(seed_dir / "round-0002/action.json")["release_monitor_labels"]


def test_worker_uses_shared_fit_and_separates_gt_from_monitor(tmp_path, monkeypatch):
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
    assert calls == ["training.csv", "candidates.csv", "monitor.csv", "evaluation.csv"]
    assert replay.read(tmp_path / "outputs/round/monitor-metrics.json")["mae"] == 1
    assert replay.read(tmp_path / "outputs/round/evaluation.json")["mae"] == 1e9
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


def test_zero_label_worker_reuses_predictions_without_new_model_noise(tmp_path, monkeypatch):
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
