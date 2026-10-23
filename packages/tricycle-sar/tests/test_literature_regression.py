"""Label boundaries, chemical encoding and executable local regression combinations."""

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tricycle_sar.literature_data import BarrierRow, minot_features, souza_features


def _csv(path: Any, fields: Any, rows: Any) -> Any:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


@pytest.fixture
def round_inputs(tmp_path: Any) -> Any:
    from tricycle_sampling.regression_round import RegressionRoundRequest

    _csv(tmp_path / "substrates.csv", ["role", "substrate_id", "smiles"], [
        ["ene", "e1", "C=C"], ["ene", "e2", "CC=C"], ["ene", "e3", "CCC=C"],
        ["diene", "d1", "C=CC=C"], ["diene", "d2", "CC=CC=C"],
        ["diene", "d3", "CCC=CC=C"],
    ])
    fields = ["path_id", "ene_id", "diene_id", "rxn_smiles", "G_T_activate"]
    _csv(tmp_path / "revealed.csv", fields, [
        ["p1", "e1", "d1", "C=C.C=CC=C>>C1=CCCCC1", 15],
        ["p2", "e2", "d1", "CC=C.C=CC=C>>CC1=CCCCC1", 20],
        ["p3", "e1", "d2", "C=C.CC=CC=C>>CC1=CCCCC1", 17],
        ["p4", "e2", "d2", "CC=C.CC=CC=C>>CC1=CCCC(C)C1", 22],
    ])
    _csv(tmp_path / "pool.csv", fields, [
        ["u1", "e3", "d1", "CCC=C.C=CC=C>>CCC1=CCCCC1", ""],
        ["u2", "e3", "d2", "CCC=C.CC=CC=C>>CCC1=CCCC(C)C1", ""],
        ["u3", "e1", "d3", "C=C.CCC=CC=C>>CCC1=CCCCC1", ""],
        ["u4", "e2", "d3", "CC=C.CCC=CC=C>>CCC1=CCCC(C)C1", ""],
    ])
    _csv(tmp_path / "descriptors.csv", ["role", "substrate_id", "dft_homo"], [
        [role, f"{prefix}{i}", -i] for role, prefix in (("ene", "e"), ("diene", "d"))
        for i in (1, 2, 3)
    ])
    return RegressionRoundRequest(
        "souza-regression-kb", str(tmp_path / "revealed.csv"), str(tmp_path / "pool.csv"),
        str(tmp_path / "substrates.csv"), 2, descriptors_csv=str(tmp_path / "descriptors.csv"),
        descriptor_protocol="synthetic test-only descriptors",
    )


def test_plan_and_label_leakage_boundary(round_inputs: Any, tmp_path: Any) -> None:
    from tricycle_sampling.regression_round import plan_round

    plan = plan_round(round_inputs)
    assert plan["revealed_paths"] == 4 and plan["pool_pairs"] == 4
    pool = Path(round_inputs.pool_csv)
    pool.write_text(pool.read_text().replace("u1,e3,d1,CCC=C.C=CC=C>>CCC1=CCCCC1,",
                                            "u1,e3,d1,CCC=C.C=CC=C>>CCC1=CCCCC1,100"))
    with pytest.raises(ValueError, match="must not contain"):
        plan_round(round_inputs)


def test_path_rows_preserved_and_mapping_not_used_as_chemical_feature() -> None:
    pytest.importorskip("rdkit")
    np = pytest.importorskip("numpy")
    a = BarrierRow("a", "e", "d", "[CH2:1]=[CH2:2].C=CC=C>>C1=CCCCC1", "C=C", "C=CC=C", 10)
    b = replace(a, path_id="b", rxn_smiles="C=C.C=CC=C>>C1=CCCCC1", target=30)
    descriptors = {("ene", "e"): (1,), ("diene", "d"): (2,)}
    features = souza_features([a, b], descriptors)
    assert features.shape == (2, 2050)
    np.testing.assert_array_equal(features[0], features[1])
    assert set(features[0, :2048]) <= {-1, 0, 1}
    assert minot_features([a, b]).shape == (2, 1024)
    assert a.target != b.target


def test_real_souza_round_retains_only_true_training_labels(round_inputs: Any, tmp_path: Any) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("rdkit")
    import joblib
    from tricycle_sampling.regression_round import execute_round, plan_round

    out = tmp_path / "round"
    plan = plan_round(round_inputs)
    result = execute_round(round_inputs, out, expected_plan_sha256=plan["plan_sha256"])
    assert result["status"] == "completed"
    assert result["selected_path_ids"]
    model = joblib.load(out / "model.joblib")
    assert len(model.model.estimators_) == 500
    assert all(tree.tree_.n_node_samples[0] <= 4 for tree in model.model.estimators_)
    assert json.loads((out / "selection.json").read_text())["strategy"] == "souza-regression-kb"
    with pytest.raises(ValueError, match="immutable"):
        execute_round(round_inputs, out)
    with pytest.raises(ValueError, match="changed"):
        execute_round(round_inputs, tmp_path / "bad", expected_plan_sha256="0" * 64)
    assert not (tmp_path / "bad").exists()


def test_minot_actual_training_and_grouped_residual_scale(round_inputs: Any, tmp_path: Any) -> None:
    pytest.importorskip("xgboost")
    pytest.importorskip("hyperopt")
    pytest.importorskip("rdkit")
    from tricycle_sampling.regression_round import execute_round

    request = replace(
        round_inputs, strategy="minot-regression-bald", descriptors_csv="", descriptor_protocol="",
        model={"ensemble_size": 2, "trials": 1, "folds": 2},
    )
    result = execute_round(request, tmp_path / "minot")
    assert len(result["selected_pair_ids"]) == 2
    assert result["model_record"]["residual_scale"] > 0
    folds = result["model_record"]["cv_path_ids"]
    assert set(folds[0]).isdisjoint(folds[1])
    assert set(folds[0] + folds[1]) == {"p1", "p2", "p3", "p4"}
    parallel = execute_round(
        replace(request, model={**request.model, "member_workers": 2}),
        tmp_path / "minot-parallel",
    )
    assert parallel["selected_pair_ids"] == result["selected_pair_ids"]
    assert parallel["selected_path_ids"] == result["selected_path_ids"]
    assert {k: v for k, v in parallel["model_record"].items() if k != "execution"} == {
        k: v for k, v in result["model_record"].items() if k != "execution"
    }
    assert (tmp_path / "minot-parallel/predictions.csv").read_bytes() == (
        tmp_path / "minot/predictions.csv"
    ).read_bytes()


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_minot_rejects_invalid_member_concurrency(value: Any) -> None:
    from tricycle_sar.literature_models import MinotConfig

    with pytest.raises(ValueError, match="member_workers"):
        MinotConfig(member_workers=value)


@pytest.mark.parametrize("value", [0, -2, True, 1.5])
def test_minot_rejects_invalid_xgb_threads(value: Any) -> None:
    from tricycle_sar.literature_models import MinotConfig

    with pytest.raises(ValueError, match="n_jobs"):
        MinotConfig(n_jobs=value)


def test_minot_all_core_threads_are_supported() -> None:
    from tricycle_sar.literature_models import MinotConfig

    assert MinotConfig(n_jobs=-1).n_jobs == -1


def _bee_assets(root: Any) -> Any:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tricycle_sar.bee_regression import build_network

    root.mkdir()
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "C", "=", ".", ">>", "1", "(", ")"]
    config = dict(vocab_size=len(tokens), hidden_size=16, num_hidden_layers=1,
                  num_attention_heads=2, intermediate_size=32, max_position_embeddings=128,
                  equivalents_vocab_size=4, type_vocab_size=2, hidden_dropout_prob=.2,
                  attention_probs_dropout_prob=.2, pad_token_id=0)
    network = build_network(config)
    state = {("bert.embeddings.equivalents_type_embeddings.weight"
              if key == "equivalents_type_embeddings.weight" else key): value
             for key, value in network.state_dict().items() if not key.startswith("classifier.")}
    torch.save(state, root / "pytorch_model.bin")
    (root / "config.json").write_text(json.dumps(config))
    (root / "vocab.txt").write_text("\n".join(tokens) + "\n")
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}


def test_bee_enrichment_gradients_mc_dropout_and_checkpoint_validation(tmp_path: Any) -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from tricycle_sar.bee_regression import BeeConfig, BeeRegressor

    root = tmp_path / "bee"
    hashes = _bee_assets(root)
    config = BeeConfig(str(root), hashes, epochs=1, batch_size=2, dropout_passes=5)
    model = BeeRegressor(config, 42)
    rows = [
        BarrierRow("a", "e1", "d1", "C=C.C=CC=C>>C1=CCCCC1", "C=C", "C=CC=C", 10),
        BarrierRow("b", "e2", "d1", "CC=C.C=CC=C>>CC1=CCCCC1", "CC=C", "C=CC=C", 20),
    ]
    encoded = model.encode(rows)
    assert model.vocab[">>"] in encoded["input_ids"][0].tolist()
    model.fit(rows, encoded)
    assert model.model.equivalents_type_embeddings.weight.grad.abs().sum() > 0
    values = model.predict_members(encoded)
    assert values.shape == (2, 5) and np.isfinite(values).all()
    assert (values.std(axis=1) > 0).all()
    np.testing.assert_array_equal(values, model.predict_members(encoded))
    bad = replace(config, asset_hashes={**hashes, "vocab.txt": "0" * 64})
    with pytest.raises(ValueError, match="hash"):
        BeeRegressor(bad, 42)


def test_bee_round_uses_native_paths_and_records_mc_adaptation(round_inputs: Any, tmp_path: Any) -> None:
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from tricycle_sampling.regression_round import execute_round

    root = tmp_path / "bee-assets"
    hashes = _bee_assets(root)
    request = replace(
        round_inputs, strategy="neves-regression-rbmal", descriptors_csv="", descriptor_protocol="",
        model={"assets": str(root), "asset_hashes": hashes, "epochs": 1,
               "dropout_passes": 3, "batch_size": 2},
    )
    result = execute_round(request, tmp_path / "neves")
    assert len(result["selected_pair_ids"]) == 2
    assert result["model_record"]["enrichment"] == "unavailable-zero"
    assert (tmp_path / "neves/model.pt").is_file()


@pytest.mark.parametrize("strategy", ["souza-regression-kb", "chemprop-cgr-bald", "chemprop-cgr-kb"])
def test_bohr_preparation_uses_shared_worker_and_portable_offline_plan(round_inputs: Any, tmp_path: Any, strategy: str) -> None:
    import os
    import subprocess
    import sys

    from tricycle_core.asset_store import resolve_input
    from tricycle_core.toml import dump_toml, load_toml
    from tricycle_sampling.regression_prepare import prepare_round

    from tricycle_sar.backends.execution import initializer_command, training_command

    if strategy != "souza-regression-kb":
        round_inputs = replace(round_inputs, strategy=strategy, descriptors_csv="",
                               descriptor_protocol="", model={"folds": 2})
    group = tmp_path / "group.toml"
    dump_toml(group, {"project_id": "test", "job_group_id": "test-group"})
    output = tmp_path / "prepared"
    path = prepare_round(round_inputs, output, group_config=group, asset_store=tmp_path / "assets")
    request = load_toml(path)
    assert "bohr" in path.name
    assert request["backward_files"] == "worker.log,results"
    task = {**request["task_defaults"], **request["task_specs"][0]}
    assert task["environment_model"] == ("souza_rf" if strategy == "souza-regression-kb" else "chemprop")
    if strategy != "souza-regression-kb":
        assert task["accelerator"] == "cuda"
    assert task["retain_checkpoint"] is False
    assert task["retain_diagnostics"] is False
    command = training_command(task, sys.executable, tmp_path / "results")
    assert command[2:4] == ["-m", "tricycle_sampling.regression_round"]
    bundle = resolve_input(output, "literature_bundle")
    runtime = resolve_input(output, "protocol-runtime")
    assert (runtime / "sar_execution.py").is_file()
    if strategy != "souza-regression-kb":
        init = initializer_command(task, runtime, tmp_path / "env", bundle)
        assert "--source-archive" in init
        assert init[init.index("--source-sha256") + 1] == hashlib.sha256(
            (runtime / "chemprop.tar.gz").read_bytes()
        ).hexdigest()
    # -I -S prevents the installed workspace from masking a missing delivery.
    code = (
        "import sys;sys.path[:0]=sys.argv[1:3];"
        "from tricycle_sampling.regression_round import RegressionRoundRequest,plan_round;"
        "from pathlib import Path;"
        "print(plan_round(RegressionRoundRequest.from_toml(Path(sys.argv[3])))['pool_paths'])"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code,
         str(bundle / "runtime"), str(runtime), str(bundle / "round.toml")],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""},
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "4"


def test_bohr_wheels_are_hashed_and_initializer_cannot_escape_bundle(
    round_inputs: Any, tmp_path: Path,
) -> None:
    from tricycle_core.asset_store import resolve_input
    from tricycle_core.toml import dump_toml, load_toml
    from tricycle_sampling.regression_prepare import prepare_round

    from tricycle_sar.backends.execution import initializer_command

    group = tmp_path / "group.toml"
    dump_toml(group, {"project_id": "test", "job_group_id": "test-group"})
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    wheel = wheels / "test-1.0-py3-none-any.whl"
    wheel.write_bytes(b"transport fixture")
    output = tmp_path / "prepared"
    request = load_toml(prepare_round(
        round_inputs, output, group_config=group, asset_store=tmp_path / "assets",
        wheelhouse=wheels,
        retain_checkpoint=True, retain_diagnostics=True,
    ))
    task = request["task_defaults"]
    assert task["retain_checkpoint"] is True and task["retain_diagnostics"] is True
    bundle = resolve_input(output, "literature_bundle")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert task["input_hashes"][f"literature_bundle/assets/wheels/{wheel.name}"] == digest
    command = initializer_command(task, tmp_path, tmp_path / "env", bundle)
    assert command[-2:] == ["--wheelhouse", str((bundle / "assets/wheels").resolve())]
    with pytest.raises(ValueError, match="inside the SAR bundle"):
        initializer_command({**task, "wheelhouse": str(wheels)}, tmp_path, tmp_path, bundle)


@pytest.mark.parametrize("strategy", ["chemprop-cgr-bald", "chemprop-cgr-kb"])
def test_cgr_trajectory_routes_new_models_through_compact_collection(
    round_inputs: Any, tmp_path: Path, monkeypatch: Any, strategy: str,
) -> None:
    """Exercise the full trajectory/collector boundary with a lightweight fit stub."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("rdkit")
    from dataclasses import asdict

    from tricycle_core.record_ledger import RecordLedger
    from tricycle_core.toml import dump_toml
    from tricycle_sampling import regression_round
    from tricycle_sampling.regression_trajectory import (
        RegressionTrajectoryRequest,
        csv_bytes,
        read_csv,
        run_trajectory,
        verify_trajectory,
    )

    fits: list[list[Any]] = []

    class Model:
        def __init__(self, config: Any, seed: int) -> None:
            self.config, self.seed = config, seed
            self.residual_scale = 1.0
            self.record = {"model": "test-fit-stub"}

        def fit(self, rows: Any, *, calibrate: bool = False) -> None:
            fits.append(list(rows))

        def predict_members(self, rows: Any) -> Any:
            assert all(row.target is None for row in rows)
            return np.array([[10, 12] for row in rows]).reshape(len(rows), 2)

        def save(self, path: Path) -> None:
            path.write_text("test fit stub")

    monkeypatch.setattr(regression_round.sar_chemprop, "ChempropRegressor", Model)
    base = replace(round_inputs, strategy=strategy, descriptors_csv="", descriptor_protocol="",
                   model={"folds": 2}, budget=2)
    for path in (Path(base.revealed_csv), Path(base.pool_csv)):
        rows = read_csv(path)
        for row in rows:
            row["rxn_smiles"] = "[CH2:1]=[CH2:2]>>[CH2:1]=[CH2:2]"
        path.write_bytes(csv_bytes(rows, list(rows[0])))
    oracle = read_csv(Path(base.revealed_csv)) + [
        {**row, "G_T_activate": str(23 + i)} for i, row in enumerate(read_csv(Path(base.pool_csv)))
    ]
    evaluation = [{**r, "G_T_activate": str(float(r["G_T_activate"]) + .25)} for r in oracle]
    (tmp_path / "oracle.csv").write_bytes(csv_bytes(oracle, list(oracle[0])))
    (tmp_path / "eval.csv").write_bytes(csv_bytes(evaluation, list(evaluation[0])))
    costs = [{"ene_id": r["ene_id"], "diene_id": r["diene_id"], "core_hours": 1} for r in oracle]
    (tmp_path / "cost.csv").write_bytes(csv_bytes(costs, list(costs[0])))
    dump_toml(tmp_path / "round.toml", asdict(base))
    request = RegressionTrajectoryRequest(str(tmp_path / "round.toml"), str(tmp_path / "oracle.csv"),
                                          str(tmp_path / "eval.csv"), str(tmp_path / "cost.csv"), "test fixture")
    output = tmp_path / "trajectory"
    run_trajectory(request, output)
    assert verify_trajectory(output) == {"status": "verified", "checkpoints": 3, "strategy": strategy}
    ledger = RecordLedger(output / "records.sqlite")
    for i in range(3):
        assert "chemprop_cgr_ensemble" in ledger.read(f"round-{i:04d}/status.csv").decode()
    assert [r.target for r in fits[0]] == [15, 20, 17, 22]


def test_real_trajectory_is_cumulative_and_evaluates_before_next_acquisition(
    round_inputs: Any, tmp_path: Path, monkeypatch: Any,
) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("rdkit")
    from dataclasses import asdict

    from tricycle_core.record_ledger import RecordLedger
    from tricycle_core.toml import dump_toml
    from tricycle_sampling.regression_trajectory import (
        RegressionTrajectoryRequest,
        read_csv,
        run_trajectory,
        verify_trajectory,
    )

    initial = read_csv(Path(round_inputs.revealed_csv))
    pool = read_csv(Path(round_inputs.pool_csv))
    oracle = initial + [{**row, "G_T_activate": str(23 + i)} for i, row in enumerate(pool)]
    fields = list(oracle[0])
    _csv(tmp_path / "oracle.csv", fields, [[r[k] for k in fields] for r in oracle])
    evaluation = [{**r, "G_T_activate": str(float(r["G_T_activate"]) + .25)} for r in oracle]
    _csv(tmp_path / "eval.csv", fields, [[r[k] for k in fields] for r in evaluation])
    _csv(tmp_path / "cost.csv", ["ene_id", "diene_id", "core_hours"],
         [[r["ene_id"], r["diene_id"], 1] for r in oracle])
    dump_toml(tmp_path / "round.toml", asdict(round_inputs))
    request = RegressionTrajectoryRequest(str(tmp_path / "round.toml"), str(tmp_path / "oracle.csv"),
                                          str(tmp_path / "eval.csv"), str(tmp_path / "cost.csv"), "synthetic test")
    output = tmp_path / "trajectory"
    result = run_trajectory(request, output)
    assert result["completed_checkpoints"] == 3
    assert verify_trajectory(output)["checkpoints"] == 3
    points = read_csv(output / "checkpoints.csv")
    assert [int(p["sampled_pairs"]) for p in points] == [4, 6, 8]
    assert [float(p["cost"]) for p in points] == [4, 6, 8]
    ledger = RecordLedger(output / "records.sqlite")
    final = json.loads(ledger.read("round-0002/selection.json"))
    assert final["selected_pair_ids"] == []
    # Oracle labels remain distinct from evaluation-only GT throughout training.
    assert "15.25" not in ledger.read("round-0000/revealed.csv").decode()
    assert ledger.verify()
    assert not (output / "live.sqlite").exists()
    assert not list(output.glob("*-wal"))

    from tricycle_sar.literature_outputs import collect_round

    published = tmp_path / "published"
    task = {"round_output": "trajectory", "round_output_kind": "trajectory", "model": "souza_rf", "fold": 0}
    collect_round(tmp_path, task, published, 0)
    assert verify_trajectory(published)["checkpoints"] == 3

    # Preserve the last closed snapshot if the next model fit fails.
    import tricycle_sampling.regression_trajectory as module

    execute = module.execute_round
    count = 0

    def fail_second(*args: Any, **kwargs: Any) -> Any:
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected second fit failure")
        return execute(*args, **kwargs)

    monkeypatch.setattr(module, "execute_round", fail_second)
    failed = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="second fit failure"):
        run_trajectory(request, failed)
    failure = json.loads((failed / "run.json").read_text())
    assert failure["status"] == "failed" and failure["completed_checkpoints"] == 1
    assert RecordLedger(failed / "records.sqlite").verify()
    collect_round(tmp_path, {**task, "round_output": "failed"}, tmp_path / "failure-results", 1)
    assert (tmp_path / "failure-results/diagnostics/round/records.sqlite").is_file()

    # A self-consistent container is insufficient if its cost chronology is wrong.
    point = json.loads(ledger.read("round-0000/checkpoint.json"))
    point["cost"] += 1
    ledger.put("round-0000/checkpoint.json", module.json_bytes(point))
    points[0]["cost"] = str(point["cost"])
    (output / "checkpoints.csv").write_bytes(module.csv_bytes(points, list(points[0])))
    result["output_sha256"] = {name: module.digest(output / name) for name in result["output_sha256"]}
    (output / "run.json").write_bytes(module.json_bytes(result))
    with pytest.raises(ValueError, match="cost is not aligned"):
        verify_trajectory(output)

    # Delivery must be executable without imports from the installed checkout.
    import os
    import subprocess
    import sys

    from tricycle_core.asset_store import resolve_input
    from tricycle_core.toml import load_toml
    from tricycle_sampling.regression_prepare import prepare_trajectory

    dump_toml(tmp_path / "group.toml", {"project_id": "test", "job_group_id": "test"})
    prepared = tmp_path / "prepared"
    batch = load_toml(prepare_trajectory(
        request, prepared, group_config=tmp_path / "group.toml", asset_store=tmp_path / "assets",
        training_timeout_seconds=21600, cpu_threads=16,
    ))
    assert batch["task_defaults"]["round_module"] == "tricycle_sampling.regression_trajectory"
    assert batch["task_defaults"]["round_output_kind"] == "trajectory"
    assert batch["task_defaults"]["training_timeout_seconds"] == 21600
    assert batch["task_defaults"]["cpu_threads"] == 16
    bundle = resolve_input(prepared, "literature_bundle")
    runtime = resolve_input(prepared, "protocol-runtime")
    code = (
        "import sys;sys.path[:0]=sys.argv[1:3];from pathlib import Path;"
        "from tricycle_sampling.regression_trajectory import RegressionTrajectoryRequest,plan_trajectory;"
        "print(plan_trajectory(RegressionTrajectoryRequest.from_toml(Path(sys.argv[3])))['evaluation_paths'])"
    )
    isolated = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(bundle / "runtime"),
         str(runtime), str(bundle / "trajectory.toml")],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""}, capture_output=True, text=True, check=True,
    )
    assert isolated.stdout.strip() == "8"
