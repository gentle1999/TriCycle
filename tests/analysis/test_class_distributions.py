"""Percentage denominators and explicit grouped tails are descriptive invariants."""

import pytest

from analysis.literature.class_distributions import proportions, top_groups


def test_within_role_percentages_use_stereoisomers_not_source_rows() -> None:
    rows = [{'class_id':'e1','role':'ene','stereoisomers':1,'source_records':100},
            {'class_id':'e2','role':'ene','stereoisomers':3,'source_records':3},
            {'class_id':'d1','role':'diene','stereoisomers':6,'source_records':6},
            {'class_id':'d0','role':'diene','stereoisomers':0,'source_records':0}]
    output, totals = proportions(rows)
    assert totals == {'ene':4,'diene':6}
    assert [r['role_percent'] for r in output] == [25,75,100,0]
    assert [r['combined_percent'] for r in output] == [10,30,60,0]


def test_grouped_tail_conserves_roles_and_keeps_empty_classes_out_of_plot() -> None:
    rows = [{'class_id':'a','role':'ene','stereoisomers':3},
            {'class_id':'b','role':'ene','stereoisomers':2},
            {'class_id':'c','role':'ene','stereoisomers':1},
            {'class_id':'z','role':'ene','stereoisomers':0},
            {'class_id':'d','role':'diene','stereoisomers':1}]
    output, _ = proportions(rows)
    groups = top_groups(output, 'ene', limit=1)
    assert groups[0]['class_id'] == 'a'
    assert groups[1]['class_id'] == 'Other 2 classes'
    assert [g['role_percent'] for g in groups] == pytest.approx([50,50])
    assert sum(g['stereoisomers'] for g in groups) == 6


def test_duplicate_class_ids_fail() -> None:
    with pytest.raises(ValueError,match='Duplicate'):
        proportions([{'class_id':'x','role':'ene','stereoisomers':1}]*2)
