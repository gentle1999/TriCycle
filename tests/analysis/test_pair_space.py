"""Protect ordered pair sampling and observed-versus-Cartesian semantics."""

import numpy as np
import pytest

from analysis.literature.pair_space import (
    cartesian_counts,
    observed_counts,
    pair_features,
    sample_pairs,
)


def test_pair_sampling_covers_exact_product_without_role_swap() -> None:
    ene, diene = np.array([10, 20]), np.array([30, 40, 50])
    pairs = sample_pairs(ene, diene, 6, 42)
    assert set(map(tuple, pairs)) == {(e, d) for e in ene for d in diene}
    assert np.array_equal(pairs, sample_pairs(ene, diene, 6, 42))
    with pytest.raises(ValueError):
        sample_pairs(ene, diene, 7, 42)


def test_observed_associations_are_not_cartesian_completed() -> None:
    labels = np.array([0, 0, 1, 2])
    observed = np.array([[0, 2], [1, 3]])
    counts = observed_counts(observed, labels, 3)
    assert counts.sum() == 2
    assert counts[1, 0] == counts[2, 0] == 1
    cartesian = cartesian_counts(labels[[0, 1]], labels[[2, 3]], 3)
    assert cartesian.sum() == 4
    assert cartesian[1, 0] == cartesian[2, 0] == 2


def test_pair_features_preserve_role_order_and_shared_identity() -> None:
    fp = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.uint8)
    result = pair_features(fp, np.array([[0, 1], [1, 0], [0, 1]]))
    assert result.tolist() == [[1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1]]
