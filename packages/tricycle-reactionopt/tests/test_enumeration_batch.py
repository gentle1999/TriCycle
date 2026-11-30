import csv
import json

import pytest
from tricycle_reactionopt.enumeration_batch import enumerate_ledger


def write_pairs(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_extension_reuses_verified_prefix_and_rejects_changed_identity(tmp_path):
    first = {"pair_id": "e1+d", "ene_id": "e1", "diene_id": "d",
             "ene_smiles": "C=C", "diene_smiles": "C=CC=C"}
    second = {**first, "pair_id": "e2+d", "ene_id": "e2", "ene_smiles": "C=CC"}
    path = tmp_path / "pairs.csv"
    write_pairs(path, [first])
    original = enumerate_ledger(path, tmp_path / "first", workers=1)
    write_pairs(path, [first, second])
    result = enumerate_ledger(path, tmp_path / "expanded", workers=1, previous=tmp_path / "first")
    assert result["reused_pairs"] == 1
    assert result["reused_routes"] == original["routes"]
    assert result["routes"] > original["routes"]
    assert json.loads((tmp_path / "expanded/manifest.json").read_text())["status"] == "succeeded"
    write_pairs(path, [{**first, "ene_smiles": "C=CCC"}, second])
    with pytest.raises(ValueError, match="substrate identity"):
        enumerate_ledger(path, tmp_path / "invalid", workers=1, previous=tmp_path / "first")
