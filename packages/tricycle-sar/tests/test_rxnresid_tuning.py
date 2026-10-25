import copy
import tarfile
from pathlib import Path

import pytest
import yaml

from tricycle_sar.backends.complete_runner import rxnresid_hyperparameters


@pytest.fixture
def base_config():
    from tricycle_sar.backends import registry

    archive = Path(registry.__file__).parent / "sources/rxnresid.tar.gz"
    with tarfile.open(archive) as source:
        return yaml.safe_load(source.extractfile("configs/rxnresid.yaml").read())


def test_tuning_preserves_data_execution_and_default_configuration(base_config):
    original = copy.deepcopy(base_config)
    configured, arguments = rxnresid_hyperparameters(base_config, {
        "learning_rate": 0.0003, "batch_size_paths": 128, "loss_evidential": 0.1,
        "dropout": 0.1, "refit_epochs": 240, "refit_learning_rate_factor": 0.1,
    })
    assert base_config == original
    assert configured["data"] == original["data"]
    for field in ("seed", "device", "mixed_precision", "group_complete_batches"):
        assert configured["training"][field] == original["training"][field]
    assert configured["training"]["learning_rate"] == 0.0003
    assert configured["training"]["batch_size_paths"] == 128
    assert configured["loss"]["evidential"] == 0.1
    assert all(configured["model"][name]["dropout"] == 0.1 for name in (
        "substrate_encoder", "path_encoder", "product_encoder", "mapping",
    ))
    assert arguments == ["--stage2-epochs", "240", "--stage2-learning-rate-factor", "0.1"]
    assert rxnresid_hyperparameters(base_config, {}) == (original, [])


@pytest.mark.parametrize("values", [
    {"seed": 43}, {"split_manifest": "other.json"}, {"mixed_precision": "bf16"},
    {"learning_rate": float("nan")}, {"learning_rate": -1}, {"batch_size_paths": True},
    {"epochs": 100.5}, {"dropout": 1.0}, {"refit_epochs": 0}, {"epochs": 100},
])
def test_invalid_or_out_of_scope_tuning_fails_closed(base_config, values):
    with pytest.raises(ValueError):
        rxnresid_hyperparameters(base_config, values)
