"""Protect independent stock fitting, shared molecular coordinates and sample units."""

from typing import Any

import numpy as np
import pytest

from analysis.literature.molecular_projection import characterize, fit_reference, split_indices
from analysis.literature.molecular_projection_report import group_indices


def test_random_samples_are_disjoint_and_reproducible() -> None:
    train, audit = split_indices(100, 60, 40, 42)
    assert not set(train) & set(audit)
    assert set(train) | set(audit) == set(range(100))
    assert np.array_equal(train, split_indices(100, 60, 40, 42)[0])
    with pytest.raises(ValueError):
        split_indices(50, 40, 20, 42)


def test_only_stock_enters_either_fit_and_other_graphs_are_transformed_once() -> None:
    class PCAProbe:
        def fit(self, x: Any) -> Any:
            self.fitted = x.copy()
            self.mean = x.mean(axis=0)
        def transform(self, x: Any) -> Any:
            return x - self.mean

    class UMAPProbe:
        def fit(self, x: Any) -> Any:
            self.fitted = x.copy()
            self.embedding_ = x[:, :2] * 2
        def transform(self, x: Any) -> Any:
            self.transformed = x.copy()
            return x[:, :2] * 2

    x = np.array([[0, 1], [900, 900], [2, 3], [-500, -500]], dtype=np.float32)
    pca, umap = PCAProbe(), UMAPProbe()
    scores, coords = fit_reference(x, np.array([2, 0, 2]), pca, umap)
    assert np.array_equal(pca.fitted, x[[0, 2]])
    assert np.array_equal(umap.fitted, scores[[0, 2]])
    assert np.array_equal(umap.transformed, scores[[1, 3]])
    assert np.array_equal(coords[[0, 2]], umap.embedding_)
    assert np.array_equal(coords, scores * 2)


def test_shared_molecule_is_not_duplicated_within_a_group_and_roles_stay_separate() -> None:
    members = [{'group': 'stock_fit', 'role': 'all', 'molecule_index': 5},
               {'group': 'selected', 'role': 'ene', 'molecule_index': 5},
               {'group': 'selected', 'role': 'ene', 'molecule_index': 5},
               {'group': 'history', 'role': 'diene', 'molecule_index': 7}]
    assert group_indices(members, 'ene', 'selected').tolist() == [5]
    assert group_indices(members, 'diene', 'stock_fit').tolist() == [5]
    assert group_indices(members, 'ene', 'history').tolist() == []


def test_fingerprints_preserve_stereo_and_remove_atom_maps_without_merging_graphs() -> None:
    a = characterize(('[CH2:1]=[CH2:2]', 3, 2048, True))
    b = characterize(('C=C', 3, 2048, True))
    assert a[0] == b[0] and np.array_equal(a[1], b[1])
    e = characterize(('F/C=C/F', 3, 2048, True))
    z = characterize(('F/C=C\\F', 3, 2048, True))
    assert e[0] != z[0] and not np.array_equal(e[1], z[1])
    assert characterize(('not-a-molecule', 3, 2048, True)) is None


def test_report_rotatable_bonds_include_amide_bond_under_nonstrict_definition() -> None:
    result = characterize(('CCNC(=O)CC', 3, 2048, True))
    # NonStrict includes the amide C-N bond, in addition to the two adjacent rotors.
    assert result[2][-1] == 3
