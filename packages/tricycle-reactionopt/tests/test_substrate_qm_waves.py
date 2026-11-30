"""Rolling dispatch submits a successor below 5% unfinished Gaussian work."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from tricycle_reactionopt import substrate_qm_waves as waves


def test_gaussian_then_orca_then_next_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "waves"
    run.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    request = {"target_dir": str(target), "task_maps": [
        {"chunk": 0, "task_count": 2000}, {"chunk": 1, "task_count": 625},
    ]}
    monkeypatch.setattr(waves, "_request", lambda _run: request)
    monkeypatch.setattr(waves, "_original_arrays_inactive", lambda _request: None)
    monkeypatch.setattr(waves, "_array_inactive", lambda _job: None)
    commands = []

    def submit(command, _run):
        commands.append(command)
        return f"{len(commands)}[].tc6000"

    monkeypatch.setattr(waves.staged, "_submit", submit)
    monkeypatch.setattr(waves.staged, "advance_orca", lambda _target, _chunk: {
        "orca_array": "orca[].tc6000", "accepted_count": 1700,
    })
    progress = waves.start(run)
    assert len(progress["waves"]) == 1
    assert commands[0][commands[0].index("-t") + 1] == "0-1999"
    assert commands[1][commands[1].index("-W") + 1] == "depend=afteranyarray:1[].tc6000"
    assert waves.start(run) == progress
    assert len(commands) == 2

    progress = waves.gaussian_done(run, 0)
    assert progress["waves"][0]["orca_array"] == "orca[].tc6000"
    assert commands[2][commands[2].index("-W") + 1] == "depend=afteranyarray:orca[].tc6000"
    progress = waves.orca_done(run, 0)
    assert progress["waves"][0]["complete"]
    assert len(progress["waves"]) == 2
    assert commands[3][commands[3].index("-t") + 1] == "0-624"
    assert len(commands) == 5
    assert json.loads((run / "progress.json").read_text()) == progress


def test_next_wave_requires_previous_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "waves"
    run.mkdir()
    monkeypatch.setattr(waves, "_request", lambda _run: {
        "target_dir": str(tmp_path),
        "task_maps": [{"chunk": 0, "task_count": 2}, {"chunk": 1, "task_count": 1}],
    })
    with pytest.raises(ValueError, match="previous wave"):
        waves._launch(run, 1)


def test_tick_releases_next_wave_only_below_five_percent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "waves"
    run.mkdir()
    monkeypatch.setattr(waves, "_request", lambda _run: {
        "target_dir": str(tmp_path),
        "task_maps": [{"chunk": 0, "task_count": 2000},
                      {"chunk": 1, "task_count": 2000}],
    })
    monkeypatch.setattr(waves, "_original_arrays_inactive", lambda _request: None)
    submitted = []

    def submit(command, _run):
        submitted.append(command)
        return f"{len(submitted)}[].tc6000"

    monkeypatch.setattr(waves.staged, "_submit", submit)
    progress = waves.start(run)
    progress["waves"][0]["gaussian_submit_intent"] = (
        datetime.now().astimezone() - timedelta(minutes=10)
    ).isoformat()
    waves._save(run, progress)
    monkeypatch.setattr(waves, "_array_remaining", lambda _job: 100)
    assert len(waves.tick(run)["waves"]) == 1
    monkeypatch.setattr(waves, "_array_remaining", lambda _job: 99)
    progress = waves.tick(run)
    assert len(progress["waves"]) == 2
    assert progress["waves"][0]["gaussian_remaining_at_release_check"] == 99
    assert len(submitted) == 4
    assert waves.tick(run) == progress
    assert len(submitted) == 4


def test_array_remaining_counts_only_unfinished_elements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Listing:
        stdout = (
            "97197[1].tc6000 name user 10:00 R pool\n"
            "97197[2].tc6000 name user 10:00 C pool\n"
            "97197[3].tc6000 name user 10:00 H pool\n"
        )

    monkeypatch.setattr(waves.subprocess, "run", lambda *_args, **_kwargs: Listing())
    assert waves._array_remaining("97197[].tc6000") == 2


def test_newly_submitted_array_waits_for_pbs_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "waves"
    run.mkdir()
    monkeypatch.setattr(waves, "_request", lambda _run: {"task_maps": [
        {"chunk": 0, "task_count": 2000}, {"chunk": 1, "task_count": 2000},
    ]})
    waves._save(run, {"waves": [{
        "chunk": 0, "task_count": 2000,
        "gaussian_array": "123[].tc6000",
        "gaussian_submit_intent": datetime.now().astimezone().isoformat(),
    }], "complete": False})
    monkeypatch.setattr(waves, "_array_remaining", lambda _job: 1)
    assert len(waves.tick(run)["waves"]) == 1


def test_prepare_accepts_unsubmitted_gaussian_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target"
    tasks = target / "tasks"
    tasks.mkdir(parents=True)
    (target / "request.json").write_text("{}")
    (tasks / "gaussian-000.json").write_text('[{"index": 0, "conformer": 0}]')
    (target / "gaussian-plan.json").write_text(json.dumps({
        "task_count": 1, "chunks": [{"chunk": 0, "task_count": 1}],
    }))
    monkeypatch.setattr(waves.staged, "_request", lambda _target: {})
    run = tmp_path / "waves"
    waves.prepare(run, target)
    request = json.loads((run / "request.json").read_text())
    assert request["task_source_file"] == "gaussian-plan.json"
    assert request["cancellation_sha256"] is None
    assert request["max_new_array_elements"] == 1


def test_hybrid_allocation_adopts_running_first_array_without_resubmission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target"
    tasks = target / "tasks"
    tasks.mkdir(parents=True)
    (target / "request.json").write_text("{}")
    for chunk in range(3):
        (tasks / f"gaussian-{chunk:03d}.json").write_text(
            f'[{{"index": {chunk}, "conformer": 0}}]'
        )
    (target / "gaussian-plan.json").write_text(json.dumps({
        "task_count": 3,
        "chunks": [{"chunk": chunk, "task_count": 1} for chunk in range(3)],
    }))
    allocation = tmp_path / "allocation.json"
    allocation.write_text(json.dumps({
        "target_dir": str(target), "pbs_chunks": [0, 1], "bohr_chunks": [2],
    }))
    monkeypatch.setattr(waves.staged, "_request", lambda _target: {})
    run = tmp_path / "replacement"
    waves.prepare(run, target, allocation)
    request = json.loads((run / "request.json").read_text())
    assert [item["chunk"] for item in request["task_maps"]] == [0, 1]
    old = tmp_path / "old"
    old.mkdir()
    (old / "request.json").write_text(json.dumps({"target_dir": str(target)}))
    (old / "progress.json").write_text(json.dumps({"waves": [{
        "chunk": 0, "task_count": 1, "gaussian_array": "123[].tc6000",
        "gaussian_gate": "124.tc6000",
    }]}))

    class Completed:
        stdout = "job_state = H\nHold_Types = su\n"

    monkeypatch.setattr(waves.subprocess, "run", lambda *_args, **_kwargs: Completed())
    monkeypatch.setattr(waves, "_original_arrays_inactive", lambda _request: None)
    commands = []

    def submit(command, _run):
        commands.append(command)
        return "125.tc6000"

    monkeypatch.setattr(waves.staged, "_submit", submit)
    progress = waves.adopt_first(run, old)
    assert progress["waves"][0]["gaussian_array"] == "123[].tc6000"
    assert progress["waves"][0]["gaussian_gate"] == "125.tc6000"
    assert len(commands) == 1
    assert "-t" not in commands[0]
    assert commands[0][commands[0].index("-W") + 1] == "depend=afteranyarray:123[].tc6000"
