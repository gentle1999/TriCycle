"""Hybrid allocation keeps PBS and Bohr task ownership disjoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tricycle_reactionopt import substrate_qm_hybrid as hybrid


def test_capacity_ratio_chooses_whole_future_chunks() -> None:
    pbs, bohr = hybrid.choose_chunks(
        [2000] * 26 + [625], bohr_workers=300, pbs_slots=65,
    )
    assert pbs == list(range(6))
    assert bohr == list(range(6, 27))


def test_allocation_excludes_completed_smoke_from_main_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target"
    (target / "tasks").mkdir(parents=True)
    source_file = (target / "source" / "tricycle-reactionopt" / "src" /
                   "tricycle_reactionopt" / "substrate_qm.py")
    source_file.parent.mkdir(parents=True)
    source_file.write_text("frozen source")
    (target / "request.json").write_text("{}")
    chunks = []
    for chunk, indices in enumerate(([0], [1, 2], [3, 4])):
        (target / "tasks" / f"gaussian-{chunk:03d}.json").write_text(json.dumps([
            {"index": index, "conformer": 0} for index in indices
        ]))
        chunks.append({"chunk": chunk, "task_count": len(indices),
                       "gaussian_array": f"{chunk + 1}[].tc6000"})
    (target / "gaussian-submission.json").write_text(json.dumps({
        "task_count": 5, "chunks": chunks,
    }))
    (target / "throttle-migration-cancellation.json").write_text(json.dumps({
        "cancelled_gaussian_arrays": [item["gaussian_array"] for item in chunks],
    }))
    rows = [{"role": "ene", "zinc_id": str(index), "fixed_substrate_id": ""}
            for index in range(5)]
    for index, row in enumerate(rows):
        destination = target / "results" / hybrid._identity(index, row)
        destination.mkdir(parents=True)
        (destination / "sampling.json").write_text(json.dumps({
            "complete": True, "charge": 0, "multiplicity": 1,
            "conformers": [{"name": f"item-{index}",
                            "coordinates": [["H", 0, 0, 0]]}],
        }))
    monkeypatch.setattr(hybrid.staged, "_request", lambda _target: {
        "original_dir": str(tmp_path), "gaussian_route": "g16", "orca_route": "orca",
    })
    monkeypatch.setattr(hybrid, "_rows", lambda _original: rows)
    run = tmp_path / "allocation"
    plan = hybrid.prepare(run, target, bohr_workers=1, pbs_slots=1,
                          smoke_index=3, smoke_conformer=0)
    assert plan["pbs_chunks"] == [0, 1]
    assert plan["bohr_chunks"] == [2]
    assert plan["pbs_task_count"] == 3
    assert plan["bohr_task_count"] == 1
    partition = json.loads((run / "partitions" / "partition-000.json").read_text())
    assert [task["index"] for task in partition["tasks"]] == [4]
