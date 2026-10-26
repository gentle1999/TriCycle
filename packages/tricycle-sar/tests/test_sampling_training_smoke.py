import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from tricycle_bohrsubmit.models import BatchRequest
from tricycle_bohrsubmit.staging import stage_batch
from tricycle_bohrsubmit.training_protocol import worker_input
from tricycle_core.io import file_sha256, write_delimited
from tricycle_core.toml import load_toml

from tricycle_sar.diagnostics import sampling_smoke as worker
from tricycle_sar.preparation.sampling_smoke import prepare


def test_prepared_delivery_and_train_refit_use_same_profile(tmp_path, monkeypatch):
    data = [{"path_id": f"p{i}", "rxn_smiles": "C=C.C=CC=C>>C1=CCCCC1", "G_T_activate": str(i),
             "ene_id": str(i).zfill(12), "diene_id": "000000000000", "prod_id": "0"}
            for i in range(20)]
    dataset = tmp_path / "dpa.csv"
    write_delimited(dataset, list(data[0]), data)
    monkeypatch.chdir(tmp_path)
    request = prepare(dataset, tmp_path / "prepared", project_id="test", group_name="test",
                      dataset_sha256=file_sha256(dataset), initial_pairs=12, added_pairs=4, monitor_pairs=4)
    value = load_toml(request)
    assert value["workers"] == 3
    assert not any("GT" in p for p in value["common_paths"])
    batch = stage_batch(BatchRequest.from_mapping(value), run_id="smoke", workdir=tmp_path, dry_run=True)
    delivered = tmp_path / "delivery"
    shutil.copytree(worker_input(batch.run_dir, "worker-000"), delivered)
    task = delivered / (delivered / "manifest.txt").read_text().strip()
    spec = load_toml(task)
    assert spec["task_id"] == "batch-128"
    for name, digest in spec["input_hashes"].items():
        assert file_sha256(delivered / "common" / name) == digest
    subprocess.run(["bash", "-n", str(delivered / "common/__bohr_task_script.sh")], check=True)
    monkeypatch.chdir(delivered / "common")
    configs = {}
    refits = []

    def execute(command, **kwargs):
        command = list(command)
        if Path(command[1]).name == "train.py":
            config = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
            out = Path(command[command.index("--output") + 1])
            out.mkdir(parents=True)
            checkpoint = out / "checkpoint.pt"
            checkpoint.write_bytes(b"weights")
            configs[str(checkpoint)] = config
        else:
            out = Path(command[command.index("--output") + 1])
            monitor = worker.rows(delivered / "common/monitor.csv")
            prediction = [{**r, "prediction": r["G_T_activate"], "target": r["G_T_activate"]} for r in monitor]
            write_delimited(out, list(prediction[0]), prediction)

    def refit(data, out, recipe, *, source, previous):
        original = configs[str(previous)]
        assert original["loss"]["evidential"] == 0.1
        assert original["training"]["learning_rate"] == 0.0003
        assert original["training"]["batch_size_paths"] == recipe["batch_size_paths"]
        refits.append(recipe["epochs"])
        checkpoint = out / "checkpoint.pt"
        checkpoint.write_bytes(b"refit")
        configs[str(checkpoint)] = original
        return checkpoint

    monkeypatch.setattr(worker, "write_all_train_manifest", lambda data, path: path.write_text(json.dumps({
        "strategy": "active_learning_all_selected_train", "folds": [{
            "fold_index": 0, "train_group_ids": ["1"], "valid_group_ids": [], "test_group_ids": []}]})))
    monkeypatch.setattr(worker, "fit_all_revealed", refit)
    monkeypatch.setattr(worker.subprocess, "run", execute)
    monkeypatch.setattr(worker.GpuMonitor, "_sample", lambda self: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=lambda p, **kw: {
        "config": configs[str(p)], "training_summary": {"epochs_completed": configs[str(p)]["training"]["epochs"]},
        "refit_summary": {"epochs_completed": configs[str(p)]["training"]["epochs"]}}))
    worker.run(task)
    summary = json.loads((delivered / "results/batch-128/summary.json").read_text())
    assert refits == [150, 300]
    assert len(summary["results"]) == 4
    assert {c["training"]["epochs"] for c in configs.values()} == {150, 300}
    assert {c["training"]["batch_size_paths"] for c in configs.values()} == {128}
    assert all(r["metrics"]["mae"] == 0 for r in summary["results"])


def test_monitor_leakage_and_changed_labels_are_rejected(tmp_path):
    rows = [{"path_id": str(i), "ene_id": str(i), "diene_id": "0", "G_T_activate": str(i)} for i in range(4)]
    for name, content in [("initial.csv", rows[:2]), ("expanded.csv", rows[:3]), ("monitor.csv", rows[1:2])]:
        write_delimited(tmp_path / name, list(rows[0]), content)
    with pytest.raises(ValueError, match="disjoint"):
        worker.validate_partitions(tmp_path)
    write_delimited(tmp_path / "monitor.csv", list(rows[0]), rows[3:])
    worker.validate_partitions(tmp_path)
    rows[0]["G_T_activate"] = "9999"
    write_delimited(tmp_path / "expanded.csv", list(rows[0]), rows[:3])
    with pytest.raises(ValueError, match="changed"):
        worker.validate_partitions(tmp_path)


def test_native_float32_targets_are_validated_but_original_labels_are_scored():
    target = 32.999321234567
    expected = [{"path_id": "a", "ene_id": "1", "diene_id": "2", "G_T_activate": str(target)}]
    predictions = [{**expected[0], "target": str(struct.unpack("f", struct.pack("f", target))[0]),
                    "prediction": str(target + 1)}]
    assert worker.monitor_metrics(predictions, expected)["mae"] == 1
    predictions[0]["target"] = str(target + 0.001)
    with pytest.raises(ValueError, match="float32-encoded"):
        worker.monitor_metrics(predictions, expected)
