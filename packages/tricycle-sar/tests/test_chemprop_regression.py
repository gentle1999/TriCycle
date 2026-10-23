"""CGR input correctness and temporary-label isolation without mocked chemistry."""

import os
from dataclasses import replace
from typing import Any

import pytest
from tricycle_sampling.models import Candidate
from tricycle_sampling.regression_round import _CGRFactory

from tricycle_sar.chemprop_regression import ChempropConfig, validate_reactions
from tricycle_sar.literature_data import BarrierRow


def test_cgr_requires_conserved_unique_mapping() -> None:
    pytest.importorskip("rdkit")
    row = BarrierRow("a", "e", "d", "[CH2:1]=[CH2:2]>>[CH2:1]=[CH2:2]", "C=C", "C=CC=C", 10)
    validate_reactions([row])
    for rxn in ("C=C>>C=C", "[CH2:1]=[CH2:1]>>[CH2:1]=[CH2:2]",
                "[CH2:1]=[CH2:2]>>[CH2:1]=[CH2:3]",
                "[CH2:1]=[CH2:2]>O>[CH2:1]=[CH2:2]"):
        with pytest.raises(ValueError, match="CGR"):
            validate_reactions([replace(row, rxn_smiles=rxn)])


def test_cgr_kb_retains_real_fit_and_refits_all_temporary_paths(monkeypatch: Any) -> None:
    np = pytest.importorskip("numpy")
    from tricycle_sampling import regression_round

    fits = []

    class Model:
        def __init__(self, config: Any, seed: int) -> None:
            self.config, self.seed = config, seed

        def fit(self, rows: Any) -> None:
            fits.append(tuple(rows))

        def predict_members(self, rows: Any) -> Any:
            return np.array([[10 + i, 14 + i] for i, _ in enumerate(rows)])

    monkeypatch.setattr(regression_round.sar_chemprop, "ChempropRegressor", Model)
    true = BarrierRow("real", "e0", "d0", "", "", "", 17)
    pool = [replace(true, path_id=f"u{i}", ene_id=f"e{i // 2 + 1}", target=None) for i in range(3)]
    main = Model(ChempropConfig(member_workers=2), 42)
    main.fit([true])
    factory = _CGRFactory([true], pool, main)
    candidates = [Candidate(row.pair_id, {}) for row in (pool[0], pool[2])]
    factory.validate(candidates)
    session = factory.create()
    prediction = session.predict(candidates)
    assert prediction[candidates[0].candidate_id]["means"] == [12, 13]
    session.believe(candidates[:1], prediction)
    assert session.model is not main
    assert session.model.config is main.config
    assert session.model.config.member_workers == 2
    assert [r.path_id for r in fits[-1]] == ["real", "u0", "u1"]
    assert [r.target for r in fits[-1]] == [17, 12, 13]
    assert fits[0] == (true,)
    assert all(row.target is None for row in pool)
    assert factory.create().model is main


@pytest.mark.parametrize("options", [
    {"ensemble_size": 1}, {"warmup_epochs": 2, "epochs": 2},
    {"dropout": float("nan")}, {"device": "auto"}, {"folds": 1},
    {"member_workers": 0}, {"member_workers": True}, {"member_workers": 1.5},
])
def test_cgr_configuration_fails_before_training(options: Any) -> None:
    with pytest.raises(ValueError):
        ChempropConfig(**options)


def test_cgr_process_members_preserve_predictions_and_oof() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("chemprop")
    from tricycle_sar.chemprop_regression import ChempropRegressor

    reactions = [
        "[CH2:1]=[CH2:2]>>[CH2:1]=[CH2:2]",
        "[CH3:1][CH:2]=[CH2:3]>>[CH3:1][CH:2]=[CH2:3]",
        "[CH3:1][CH2:2][CH:3]=[CH2:4]>>[CH3:1][CH2:2][CH:3]=[CH2:4]",
        "[CH3:1][CH:2]=[CH:3][CH3:4]>>[CH3:1][CH:2]=[CH:3][CH3:4]",
    ]
    rows = [BarrierRow(str(i), str(i), "d", rxn, "", "", 10.0 + i)
            for i, rxn in enumerate(reactions)]
    config = ChempropConfig(
        ensemble_size=2, epochs=3, warmup_epochs=1, folds=2,
        message_hidden_dim=16, ffn_hidden_dim=16, num_workers=0, device="cpu",
    )
    serial = ChempropRegressor(config, 42)
    parallel = ChempropRegressor(replace(config, member_workers=2), 42)
    serial.fit(rows, calibrate=True)
    parallel.fit(rows, calibrate=True)
    np.testing.assert_array_equal(serial.predict_members(rows), parallel.predict_members(rows))
    assert parallel.residual_scale == serial.residual_scale
    assert parallel.record["cv_path_ids"] == serial.record["cv_path_ids"]
    assert parallel.record["member_seeds"] == serial.record["member_seeds"]
    assert os.getpid() not in parallel.record["execution"]["worker_pids"]
