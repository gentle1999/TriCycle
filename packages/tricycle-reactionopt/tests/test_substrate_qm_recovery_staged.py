"""Checks for sequential rescue seeds and the staged recovery gate."""

import json
from pathlib import Path

import pytest
from tricycle_reactionopt import substrate_qm_recovery_staged as rescue


def _case(index: int, category: str = "embedding_failure") -> dict:
    return {"index": index, "identity": f"case-{index}", "category": category,
            "smiles": "O", "role": "ene"}


def test_failed_seed_queues_only_the_next_approved_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(936)
    request = {"cases": [case], "embedding_seeds": [3408, 3409, 3410],
               "smoke_indices": {"embedding_failure": 936}}
    subrun = tmp_path / "seed-3408"
    destination = subrun / "results" / case["identity"]
    destination.mkdir(parents=True)
    monkeypatch.setattr(rescue, "_context", lambda _run: (
        tmp_path, request, case, {"seed": 3408},
    ))
    next_run = tmp_path / "seed-3409"
    monkeypatch.setattr(rescue, "_prepare_case", lambda _root, _index, _seed: next_run)
    submissions = []
    monkeypatch.setattr(rescue.staged, "submit_samples", lambda path: (
        submissions.append(path) or {"sample_array": "next[].tc6000"}
    ))
    outcome = rescue.advance_seed(subrun)
    assert outcome["next_seed"] == 3409
    assert "success" not in outcome
    assert submissions == [next_run]
    assert not (tmp_path / "case-results" / "936.json").exists()
    assert rescue.advance_seed(subrun) == outcome
    assert submissions == [next_run]


def test_accepted_single_point_stops_seed_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(936)
    request = {"cases": [case], "embedding_seeds": [3408, 3409],
               "smoke_indices": {"embedding_failure": 936}}
    subrun = tmp_path / "seed-3408"
    destination = subrun / "results" / case["identity"]
    destination.mkdir(parents=True)
    (destination / "c00.orca.json").write_text(json.dumps({
        "complete": True, "outcome": "accepted", "name": "c00",
    }))
    monkeypatch.setattr(rescue, "_context", lambda _run: (
        tmp_path, request, case, {"seed": 3408},
    ))
    monkeypatch.setattr(rescue, "submit_batch_if_ready", lambda _root: None)
    monkeypatch.setattr(rescue, "_prepare_case", lambda *_args: pytest.fail("next seed queued"))
    outcome = rescue.advance_seed(subrun)
    assert outcome["success"] is True
    assert outcome["accepted_conformers"] == ["c00"]
    assert json.loads((tmp_path / "case-results" / "936.json").read_text())[
        "success"
    ] is True


def test_batch_gate_submits_only_categories_with_successful_smokes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    categories = ["embedding_failure", "all_imaginary_frequency",
                  "gaussian_optimization_failure"]
    cases = [_case(index, category) for index, category in enumerate(categories)]
    cases += [_case(index + 10, category) for index, category in enumerate(categories)]
    request = {"cases": cases, "embedding_seeds": [3408],
               "smoke_indices": {category: index for index, category in enumerate(categories)}}
    monkeypatch.setattr(rescue, "_root_request", lambda _root: request)
    results = tmp_path / "case-results"
    results.mkdir()
    for index in range(2):
        (results / f"{index}.json").write_text(json.dumps({
            "success": index == 1,
        }))
    assert rescue.submit_batch_if_ready(tmp_path) is None
    (results / "2.json").write_text('{"success": true}')
    submitted = []
    monkeypatch.setattr(rescue, "_prepare_case", lambda _root, index, _seed: (
        tmp_path / f"case-{index}"
    ))
    monkeypatch.setattr(rescue.staged, "submit_samples", lambda path: (
        submitted.append(path) or {"sample_array": f"{path.name}[].tc6000"}
    ))
    receipt = rescue.submit_batch_if_ready(tmp_path)
    assert receipt is not None and receipt["complete"]
    assert [path.name for path in submitted] == ["case-11", "case-12"]
    assert rescue.submit_batch_if_ready(tmp_path) == receipt
    assert len(submitted) == 2
