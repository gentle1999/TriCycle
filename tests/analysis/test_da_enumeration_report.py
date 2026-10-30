"""Report totals must come from the selected audit, not a previous experiment."""

import json
import sys
from pathlib import Path

import pytest

from analysis.literature import da_enumeration_report as report


def test_report_uses_bound_audit_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audit, output = tmp_path / "audit", tmp_path / "report"
    audit.mkdir()
    manifest = {
        "status": "passed", "bindings": {}, "outputs": {}, "rdkit": "test-version",
        "config": {"selection_dir": str(tmp_path / "selected"), "selection_freeze_sha256": "fixture"},
        "coverage": {"ene": {"molecules": 3, "classes": 2}, "diene": {"molecules": 7, "classes": 4}},
        "counts": {"products": 11, "connectivities": 9, "pathways": 20, "assignments": 30},
        "pair_checks": 12, "unique_smiles_pairs": 10,
        "groups": {"class_matrix": {"checks": 8, "products": 11, "connectivities": 9,
                                     "pathways": 20, "assignments": 30}},
    }
    (audit / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(report, "CASES", [])
    monkeypatch.setattr(report, "REJECTED", [])
    monkeypatch.setattr(sys, "argv", ["report", str(audit), str(output)])
    report.main()
    text = (output / "report.md").read_text()
    assert "3 enes and 7 dienes" in text
    assert "2 × 4" in text
    assert "21 substrate pairs" in text
    assert "11 product records" in text
    assert "test-version" in text
    assert "50,833" not in text and "136 resonance-related failures" not in text
