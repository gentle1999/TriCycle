"""Frozen sampling recipes survive delivery, initial fitting and native refits."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tricycle_sar import rxnresid
from tricycle_sar.sampling_runtime import stage, verify


@pytest.mark.parametrize("overrides", [{}, {"epochs": 73, "batch_size_paths": 256}])
def test_profile_reaches_initial_model_and_refit_checkpoint(tmp_path, monkeypatch, overrides):
    delivery = tmp_path / "delivery"
    stage(delivery)
    verify(delivery)
    recipe = rxnresid.sampling_training_recipe(overrides)
    source = delivery / "rxnresid"
    checkpoints = {}

    def save(value, path):
        checkpoints[str(path)] = copy.deepcopy(value)
        Path(path).write_bytes(b"fake weights")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        load=lambda path, **kw: copy.deepcopy(checkpoints[str(path)]), save=save))
    monkeypatch.setattr(rxnresid, "write_all_train_manifest", lambda data, path: path.write_text("{}"))
    import tricycle_sar.backends
    backend = SimpleNamespace(
        training_command=lambda **kw: ("train", kw),
        refit_command=lambda **kw: ("refit", kw),
    )
    monkeypatch.setattr(tricycle_sar.backends, "get_backend", lambda name: backend)
    commands = []

    def execute(command, **kwargs):
        phase, options = command
        commands.append(command)
        if phase == "train":
            config = yaml.safe_load(Path(options["config"]).read_text())
        else:
            config = checkpoints[options["checkpoint"]]["config"]
        output = Path(options["output"])
        output.mkdir()
        save({"config": config}, output / "checkpoint.pt")

    monkeypatch.setattr("subprocess.run", execute)
    first = rxnresid.fit_all_revealed(tmp_path / "initial.csv", tmp_path / "initial", recipe, source=source)
    last = rxnresid.fit_all_revealed(tmp_path / "expanded.csv", tmp_path / "refit", recipe,
                                   source=source, previous=first)
    initial, refit = (checkpoints[str(p)]["config"] for p in (first, last))
    assert initial["training"] == refit["training"]
    assert initial["loss"] == refit["loss"]
    assert initial["loss"]["evidential"] == recipe["hyperparameters"]["loss_evidential"]
    for key in ("learning_rate", "component_learning_rate"):
        assert initial["training"][key] == recipe["hyperparameters"][key]
    assert initial["training"]["early_stopping"]["patience"] == recipe["hyperparameters"]["patience"]
    assert initial["data"]["path"] != refit["data"]["path"]
    assert refit["data"]["path"] == str(tmp_path / "expanded.csv")
    for _, options in commands:
        assert options["epochs"] == recipe["epochs"]
        assert options["batch_size"] == recipe["batch_size_paths"]
        assert not any("factor" in key for key in options)
    assert initial["training"]["epochs"] == recipe["epochs"]
    assert initial["training"]["batch_size_paths"] == recipe["batch_size_paths"]


@pytest.mark.parametrize("values", [
    {"epochs": 0}, {"batch_size_paths": 1.5}, {"epohs": 450},
    {"hyperparameters": {"refit_learning_rate_factor": 1}},
    {"hyperparameters": {"learning_rate": float("nan")}},
])
def test_invalid_sampling_recipe_fails_before_submission(values):
    with pytest.raises(ValueError):
        rxnresid.sampling_training_recipe(values)


def test_explicit_native_defaults_do_not_mutate_current_profile():
    assert rxnresid.sampling_training_recipe({"hyperparameters": {}})["hyperparameters"] == {}
    assert rxnresid.sampling_training_recipe()["hyperparameters"]
