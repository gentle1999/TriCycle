"""Check the published five-seed step-curve aggregation contract."""

import pytest

from analysis.sampling.v3_baseline_figure import METHODS, _aggregate, _check_coverage


def _rows() -> list[dict]:
    return [
        {
            "method": method,
            "seed": seed,
            "round_index": round_index,
            "cost": 10 + seed + 10 * round_index,
            "mae": 4 - round_index / 20,
        }
        for method in METHODS
        for seed in range(5)
        for round_index in range(40)
    ]


def test_aggregate_uses_latest_affordable_checkpoint_per_seed() -> None:
    rows = _rows()
    _check_coverage(rows, METHODS)
    curves = _aggregate(rows)
    first_method = [point for point in curves if point["method"] == METHODS[0]]
    at_twenty = next(point for point in first_method if point["cost"] == 20)
    assert at_twenty["mean_mae"] == pytest.approx((3.95 + 4 * 4) / 5)
    assert first_method[0]["cost"] == 14
    assert first_method[-1]["cost"] == 400
    assert all(point["n_seeds"] == 5 for point in curves)


def test_incomplete_seed_is_rejected() -> None:
    rows = _rows()
    rows.pop()
    with pytest.raises(ValueError, match="Incomplete trajectory"):
        _check_coverage(rows, METHODS)
