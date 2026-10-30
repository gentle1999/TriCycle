"""V3 preserves the v1 loop while removing all auxiliary training and splits."""

from typing import Any

import pytest
from tricycle_sampling.replay import core_hours, mae

from tests.test_replay_mae import MaeWorkerTests as _MaeWorkerTests


class V3WorkerTests(_MaeWorkerTests):
    protocol_name = core_hours.V3_NAME
    protocol_review = True
    protocol_guidance = "coverage-cost-guided-v1"


def test_v3_protocol_round_trip_and_panel_rejection() -> None:
    config = {"decision_protocol": {
        "name": core_hours.V3_NAME, "feedback": True, "review": True,
        "guidance": "coverage-cost-guided-v1", "evaluation_budgets_core_hours": [50, 100],
    }}
    parsed = mae.settings(config)
    assert parsed is not None
    assert parsed["objective"] == core_hours.OBJECTIVE
    assert mae.settings({"decision_protocol": parsed}) == parsed
    with pytest.raises(ValueError, match="auxiliary validation panels"):
        mae.settings({**config, "validation_panels": {"0": ["a"]}})


@pytest.mark.parametrize("round_index", [0, 1])
def test_unavailable_feedback_does_not_fit_auxiliary_or_fabricate_error(tmp_path: Any, monkeypatch: Any, round_index: Any) -> None:
    from tricycle_core.io import file_sha256, write_json
    from tricycle_sampling.replay import campaign, worker

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(worker.baseline, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "verify_sar_runtime", lambda *args: None)
    row = dict(path_id="p", source_mapped_reaction_id="p", source_row_index=0,
               rxn_smiles="CC.C>>CCC", G_T_activate=1, ene_id="1", diene_id="2", prod_id=0)
    for name in ("training.csv", "candidates.csv"):
        campaign.write_table(tmp_path / name, [row])
    campaign.write_table(tmp_path / "newly-revealed.csv", [], list(row))
    if round_index:
        (tmp_path / "previous.pt").write_bytes(b"previous")
    inputs = {p.name: file_sha256(p) for p in tmp_path.iterdir()}
    request = dict(round_index=round_index, training={}, source_revision="test",
                   sar_backend={"source_revision": "test"}, evaluate_gt=False,
                   reuse_checkpoint=bool(round_index), need_decision=True, input_hashes=inputs,
                   mae_protocol={"name": core_hours.V3_NAME})
    write_json(tmp_path / "request.json", request)
    calls = []

    def fit(data: Any, out: Any, recipe: Any, previous: Any) -> Any:
        assert data.name == "training.csv" and previous is None
        calls.append("main-fit")
        out.mkdir(parents=True)
        path = out / "checkpoint.pt"
        path.write_bytes(b"main")
        return path

    def predict(checkpoint: Any, data: Any, out: Any, recipe: Any) -> Any:
        assert data.name == "candidates.csv"
        calls.append("candidates")
        campaign.write_table(out, [{**row, "prediction": 2}])
        return []

    monkeypatch.setattr(worker, "fit", fit)
    monkeypatch.setattr(worker, "predict", predict)
    worker.run(tmp_path / "request.json")
    assert calls == (["candidates"] if round_index else ["main-fit", "candidates"])
    output = tmp_path / "outputs/round"
    metrics = campaign.read(output / "model-metrics.json")
    assert metrics["status"] == ("no-new-labels" if round_index else "initial-round")
    assert metrics["n_pairs"] == 0 and "mae" not in metrics and "rmse" not in metrics
    assert not list(output.rglob("*validation*"))
    assert not (output / "pre-update-predictions.csv").exists()
