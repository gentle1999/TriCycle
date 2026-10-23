"""Historical overlap ignores stereo annotation, without changing chemistry."""

from analysis.literature.connectivity_coverage import connectivity_key, stock_overlap


def test_connectivity_ignores_unspecified_and_different_stereochemical_annotations():
    assert connectivity_key('CC=CC') == connectivity_key('C/C=C/C') == connectivity_key('C/C=C\\C')
    assert connectivity_key('CC(O)F') == connectivity_key('C[C@H](O)F') == connectivity_key('C[C@@H](O)F')


def test_connectivity_retains_isotopes_charge_and_bond_orders():
    assert connectivity_key('[13CH3]C=C') != connectivity_key('CC=C')
    assert connectivity_key('[NH4+]') != connectivity_key('N')
    assert connectivity_key('CC=CC') != connectivity_key('CCCC')
    assert connectivity_key('[CH2:1]=[CH2:2]') == connectivity_key('C=C')


def test_stock_overlap_does_not_reject_history_with_missing_stereo():
    pairs = [{'ene_smiles': 'CC=CC', 'diene_smiles': 'C=CC=C'},
             {'ene_smiles': 'C/C=C\\C', 'diene_smiles': 'C=CC=C'}]
    measured = stock_overlap(pairs, ['C/C=C/C'], ['C=CC=C'])
    assert measured == {'stock_measured': True, 'historical_ene_overlap': 1,
                        'historical_diene_overlap': 1, 'historical_pair_availability': 1}
    assert stock_overlap(pairs, ['C=CC=C'], ['C/C=C/C'])['historical_pair_availability'] == 0


def test_unmeasured_stock_is_distinct_from_zero_overlap():
    pairs = [{'ene_smiles': 'CC=CC', 'diene_smiles': 'C=CC=C'}]
    assert stock_overlap(pairs, None, None)['historical_pair_availability'] is None
    assert stock_overlap(pairs, [], [])['historical_pair_availability'] == 0
