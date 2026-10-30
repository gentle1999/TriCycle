"""The independent audit must retain product evidence and explicit failures."""

from analysis.literature.da_enumeration_audit import evaluate


def test_class_matrix_audit_checks_alkyne_products_and_preserves_pathways() -> None:
    result = evaluate(
        {
            "group": "class_matrix",
            "ene_smiles": "C#C",
            "diene_smiles": "C=CC=C",
            "ene_id": "ene",
            "diene_id": "diene",
        }
    )
    assert "error" not in result
    assert result["products"]
    assert result["connectivities"] == 1
    assert result["audit"]["pathways_expected"] == result["audit"]["pathways_visited"]
    assert all(row["enumeration_complete"] for row in result["products"])


def test_audit_retains_invalid_pair_as_failure() -> None:
    task = {
        "group": "class_matrix",
        "ene_smiles": "C#N",
        "diene_smiles": "C=CC=C",
        "ene_id": "nitrile",
        "diene_id": "diene",
    }
    result = evaluate(task)
    assert result["task"] == task
    assert "error" in result
    assert "products" not in result
