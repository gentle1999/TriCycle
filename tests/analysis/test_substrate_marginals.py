"""Protect independent dimensions, molecular weights and unresolved history."""

from collections import Counter

import pytest

from analysis.literature.substrate_marginals import (
    DIMENSIONS,
    GROUPS,
    add_features,
    comparison_rows,
    marginal_values,
)


def test_ring_continuations_are_distinguished_from_extra_substituents() -> None:
    f = {'center_type': 'CC_double', 'substitution_total': 2, 'extra_substitution_total': 0,
         'oriented_ring_bonds': '1', 'aromatic_core': False,
         'local_functional_tags': ['carbonyl', 'carbonyl', 'oxygen_attached']}
    values = marginal_values(f)
    assert values['substitution_total'] == ['2']
    assert values['extra_substitution_total'] == ['0']
    assert values['ring_bonds'] == ['1']
    assert values['center_type'] == ['CC_double']
    assert values['local_functional_tags'] == ['carbonyl', 'oxygen_attached']


def test_unassigned_history_stays_in_all_denominators_and_zero_baseline_is_explicit() -> None:
    counts: dict[str, dict[str, dict[str, Counter[str]]]] = {r: {g: {d: Counter() for d in DIMENSIONS} for g in GROUPS} for r in ('ene', 'diene')}
    totals = {r: {'screened': 4, 'selected': 1, 'history': 2} for r in counts}
    f = {'center_type': 'CC_double', 'substitution_total': 0, 'extra_substitution_total': 0,
         'oriented_ring_bonds': '0', 'aromatic_core': False, 'local_functional_tags': []}
    for role in counts:
        add_features(counts[role]['screened'], f, 4)
        add_features(counts[role]['selected'], f)
        add_features(counts[role]['history'], f)
        add_features(counts[role]['history'], None)
    rows = comparison_rows(counts, totals)
    assigned = next(r for r in rows if r['role'] == 'ene' and r['group'] == 'history'
                    and r['dimension'] == 'center_type' and r['category'] == 'CC_double')
    assert assigned['fraction'] == pytest.approx(.5)
    assert assigned['difference_pp'] == pytest.approx(-50)
    unassigned = next(r for r in rows if r['role'] == 'ene' and r['group'] == 'history'
                      and r['dimension'] == 'center_type' and r['category'] == 'Unassigned')
    assert unassigned['baseline_zero'] and unassigned['fold_vs_screened'] is None
