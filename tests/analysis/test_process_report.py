"""First-outcome report prefixes preserve native counting units."""

from copy import deepcopy
from typing import Any

import pytest

from analysis.literature.process_report import screening_stages


def fixture() -> Any:
    counts = {
        "invalid_smiles": 1,
        "disallowed_element": 2,
        "net_charge": 1,
        "radical": 1,
        "no_reactive_substructure": 3,
        "too_many_ene_sites": 2,
        "too_many_diene_sites": 1,
        "too_many_total_sites": 1,
        "long_terminal_alkyl": 2,
        "unspecified_stereo": 1,
        "accepted": 2,
        "classified_as_diene": 3,
    }
    return (
        {"records_processed": 20, "counts": {"ene": counts, "diene": {"accepted": 3}}},
        {
            "roles": {
                "ene": {"classified_stereoisomers": 2},
                "diene": {"classified_stereoisomers": 2},
            }
        },
    )


def test_native_prefixes_preserve_duplicate_rows_until_identity_pooling() -> None:
    screen, full = fixture()
    original = deepcopy(screen)
    rows = screening_stages(screen, full)
    assert rows[-2]["remaining_records"] == 5
    assert rows[-1]["remaining_records"] == 5
    assert rows[-1]["remaining_stereoisomers"] == 4
    assert sum(r["removed_records"] for r in rows) == 15
    assert [r["remaining_records"] for r in rows] == sorted(
        (r["remaining_records"] for r in rows), reverse=True
    )
    assert len([r for r in rows if "R05" in r["rule"]]) == 1
    assert all(r["remaining_stereoisomers"] is None for r in rows[:-1])
    assert screen == original


def test_unexplained_first_outcomes_cannot_be_reported_as_success() -> None:
    screen, full = fixture()
    screen["counts"]["ene"]["long_terminal_alkyl"] -= 1
    with pytest.raises(ValueError, match="conserve"):
        screening_stages(screen, full)
