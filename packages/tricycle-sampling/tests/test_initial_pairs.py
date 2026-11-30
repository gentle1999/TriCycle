import csv
import gzip
import hashlib
import itertools
import json

import numpy as np
import pytest
from tricycle_sampling.initial_pairs import (
    _carry_over_pairs,
    _history_overlap,
    _selection_fingerprint,
    allocate_quotas,
)


def test_quotas_match_exhaustive_l1_optimum_and_cover_roles():
    ene, diene, budget = [2, 3], [4, 2], 8
    q = np.asarray(allocate_quotas(ene, diene, budget))
    cap = np.outer(ene, diene)
    target = budget * cap / cap.sum()
    possible = []
    for v in itertools.product(*(range(1, int(c) + 1) for c in cap.ravel())):
        a = np.asarray(v).reshape(2, 2)
        if a.sum() == budget and (a.sum(1) >= ene).all() and (a.sum(0) >= diene).all():
            possible.append(float(abs(a - target).sum()))
    assert float(abs(q - target).sum()) == pytest.approx(min(possible))
    assert allocate_quotas(ene, diene, budget) == q.tolist()


def test_infeasible_coverage_budget_is_rejected():
    with pytest.raises(ValueError, match="budget"):
        allocate_quotas([2, 3], [4, 2], 5)


def test_promoted_selection_verifies_its_baseline_and_manifest(tmp_path):
    baseline = tmp_path / "baseline"
    final = tmp_path / "final"
    baseline.mkdir()
    final.mkdir()
    original = {"status": "succeeded", "selected_revalidated": True,
                "fingerprint": {"radius": 3, "bits": 2048, "includeChirality": True}}
    (baseline / "selection.json").write_text(json.dumps(original))
    promoted = {"schema_version": "success-preserving-selection-v1",
                "status": "succeeded", "request": {"baseline_dir": str(baseline)},
                "baseline_sha256": hashlib.sha256((baseline / "selection.json").read_bytes()).hexdigest(),
                "roles": {role: {"minimum_distance_preserved": True}
                          for role in ("ene", "diene")}}
    path = final / "selection.json"
    path.write_text(json.dumps(promoted))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert _selection_fingerprint(final, promoted, digest) == original["fingerprint"]
    with pytest.raises(ValueError, match="manifest hash"):
        _selection_fingerprint(final, promoted, "0" * 64)


def test_embedding_replacement_verifies_one_bound_class_local_swap(tmp_path):
    baseline = tmp_path / "baseline"
    source = tmp_path / "source"
    replacement = tmp_path / "replacement"
    for folder in (baseline, source, replacement):
        folder.mkdir()
    fingerprint = {"radius": 3, "bits": 2048, "includeChirality": True}
    (baseline / "selection.json").write_text(json.dumps({
        "status": "succeeded", "selected_revalidated": True, "fingerprint": fingerprint,
    }))
    original = {"schema_version": "success-preserving-selection-v1", "status": "succeeded",
                "request": {"baseline_dir": str(baseline)},
                "baseline_sha256": hashlib.sha256((baseline / "selection.json").read_bytes()).hexdigest(),
                "roles": {role: {"minimum_distance_preserved": True}
                          for role in ("ene", "diene")}}
    for role in ("ene", "diene"):
        with (source / f"selected-{role}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["zinc_id", "isomeric_smiles", "class_id"])
            writer.writeheader()
            writer.writerows({"zinc_id": str(i), "isomeric_smiles": f"old-{role}-{i}",
                              "class_id": "same-class"} for i in range(1000))
        original["roles"][role]["selected_sha256"] = hashlib.sha256(
            (source / f"selected-{role}.csv").read_bytes()).hexdigest()
    (source / "selection.json").write_text(json.dumps(original))
    (replacement / "selected-ene.csv").write_bytes((source / "selected-ene.csv").read_bytes())
    with (source / "selected-diene.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[10].update(zinc_id="replacement", isomeric_smiles="replacement-smiles")
    with (replacement / "selected-diene.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    failure = tmp_path / "failure.json"
    failure.write_text('{"complete":false,"error":"stereochemistry"}')
    record = {
        "schema_version": "tricycle.embedding-replacement/v1", "status": "succeeded",
        "source_selection_dir": str(source),
        "source_selection_manifest_sha256": hashlib.sha256(
            (source / "selection.json").read_bytes()).hexdigest(),
        "failed_sampling_json": str(failure),
        "failed_sampling_sha256": hashlib.sha256(failure.read_bytes()).hexdigest(),
        "replacement_conformers": 1, "selected_counts": {"ene": 1000, "diene": 1000},
        "class_minimum_distance_before": 0.5, "class_minimum_distance_after": 0.5,
        "role": "diene", "failed_zinc_id": "10", "replacement_zinc_id": "replacement",
        "class_id": "same-class", "outputs": {role: hashlib.sha256(
            (replacement / f"selected-{role}.csv").read_bytes()).hexdigest()
            for role in ("ene", "diene")},
    }
    path = replacement / "selection.json"
    path.write_text(json.dumps(record))
    assert _selection_fingerprint(replacement, record, hashlib.sha256(path.read_bytes()).hexdigest()) == fingerprint
    record["class_minimum_distance_after"] = 0.4
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="reduced class diversity"):
        _selection_fingerprint(replacement, record, hashlib.sha256(path.read_bytes()).hexdigest())


def test_history_overlap_requires_stereo_exact_substrates_and_complete_source(tmp_path):
    source = tmp_path / "accepted.csv.gz"
    reactions = [
        "[CH2:1]=[CH2:2].[CH2:3]=[CH:4][CH:5]=[CH2:6]>>"
        "[CH2:1]1[CH2:2][CH:3]=[CH:4][CH2:5][CH2:6]1"
    ]
    with gzip.open(source, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["mapped_reaction_smiles", "ts_structure"])
        writer.writeheader()
        writer.writerow({"mapped_reaction_smiles": reactions[0], "ts_structure": ""})
    (tmp_path / "manifest.json").write_text(json.dumps({
        "status": "complete", "data": source.name, "total_unique_successes": 1,
    }))
    tables = [[{"isomeric_smiles": "C=C"}], [{"isomeric_smiles": "C=CC=C"}]]
    pairs, routes, summary = _history_overlap(source, tables)
    assert pairs == [{"ene_index": 0, "diene_index": 0, "accepted_routes": 1}]
    assert len(routes) == summary["selected_accepted_routes"] == 1


def test_carry_over_reindexes_only_pairs_in_new_stereo_space(tmp_path):
    old_selection = tmp_path / "old-selection"
    old_pairs = tmp_path / "old-pairs"
    old_selection.mkdir()
    old_pairs.mkdir()
    fingerprint = {"radius": 3, "bits": 2048, "includeChirality": True}
    freeze = hashlib.sha256(b"{}").hexdigest()
    (old_selection / "selection.json").write_text(json.dumps({
        "status": "succeeded", "selected_revalidated": True,
        "freeze_sha256": freeze, "outputs": {}, "fingerprint": fingerprint}))
    ids = {role: role + "-" + hashlib.sha256(smiles.encode()).hexdigest()[:20]
           for role, smiles in (("ene", "C=C"), ("diene", "C=CC=C"))}
    with (old_pairs / "pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["pair_id", "ene_id", "diene_id",
                                                    "ene_smiles", "diene_smiles"])
        writer.writeheader()
        writer.writerow({"pair_id": ids["ene"] + "+" + ids["diene"],
                         "ene_id": ids["ene"], "diene_id": ids["diene"],
                         "ene_smiles": "C=C", "diene_smiles": "C=CC=C"})
    hashes = {}
    for role in ("ene", "diene"):
        path = old_selection / f"selected-{role}.csv"
        path.write_text("old frozen table\n")
        hashes[role] = hashlib.sha256(path.read_bytes()).hexdigest()
    (old_pairs / "manifest.json").write_text(json.dumps({
        "schema": "tricycle.initial-pairs/v1", "status": "succeeded",
        "selection_dir": str(old_selection), "freeze_sha256": freeze,
        "selected_table_sha256": hashes, "selected_pairs": 1,
        "files": {"pairs.csv": hashlib.sha256((old_pairs / "pairs.csv").read_bytes()).hexdigest()}}))
    current = [[{"identity_id": ids["ene"], "isomeric_smiles": "C=C",
                 "class_id": "ene-new"}],
               [{"identity_id": ids["diene"], "isomeric_smiles": "C=CC=C",
                 "class_id": "diene-new"}]]
    rows, summary = _carry_over_pairs(old_pairs, current, fingerprint)
    assert len(rows) == summary["retained_pairs"] == 1
    assert (rows[0]["ene_index"], rows[0]["diene_index"]) == (0, 0)
    assert (rows[0]["ene_class"], rows[0]["diene_class"]) == ("ene-new", "diene-new")
    rows, summary = _carry_over_pairs(old_pairs, [current[0], []], fingerprint)
    assert rows == []
    assert summary["excluded_pairs"] == 1
