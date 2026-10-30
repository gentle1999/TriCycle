"""Protect molecular motif semantics and historical prevalence denominators."""

from tricycle_reactionopt.screening_rules import ScreeningRules, SubstrateScreener

from analysis.literature.structure_preferences import (
    assemble_molecules,
    molecular_features,
    summarize_motifs,
)


def test_nitrile_is_distinct_from_an_alkyne_reaction_handle():
    screener = SubstrateScreener(ScreeningRules())
    nitrile = molecular_features('C=CC#N', screener)
    alkyne = molecular_features('C#CC', screener)
    assert nitrile['nitrile'] and not nitrile['carbon_carbon_triple']
    assert alkyne['carbon_carbon_triple'] and not alkyne['nitrile']
    assert nitrile['screening_ene_first_reason'] == alkyne['screening_ene_first_reason'] == 'accepted'


def test_alkyl_diagnostic_matches_rooted_radius_gate():
    screener = SubstrateScreener(ScreeningRules())
    branched = molecular_features('C=CC(C)(C)C', screener)
    linear = molecular_features('C=CCCC', screener)
    assert branched['largest_terminal_alkyl'] == 4
    assert branched['largest_terminal_alkyl_radius'] == 2
    assert not branched['long_terminal_alkyl']
    assert branched['screening_ene_first_reason'] == 'accepted'
    assert linear['largest_terminal_alkyl_radius'] == 3
    assert linear['long_terminal_alkyl']
    assert linear['screening_ene_first_reason'] == 'long_terminal_alkyl'


def test_aromatic_kekule_and_approved_ring_cores_remain_visible():
    screener = SubstrateScreener(ScreeningRules())
    benzene = molecular_features('c1ccccc1', screener)
    cyclopentadiene = molecular_features('C1C=CC=C1', screener)
    assert benzene['ene_requires_aromatic_kekule']
    assert benzene['screening_ene_first_reason'] == 'no_reactive_substructure'
    assert not benzene['terminal_CC']
    assert cyclopentadiene['cyclopentadiene']
    assert cyclopentadiene['screening_diene_first_reason'] == 'accepted'


def test_product_repeats_do_not_duplicate_molecules_or_paper_prevalence():
    rows = {
        key: {'catalyst_only_eligibility': 'include_data', 'sources': 'https://doi.org/10.paper/a',
              'source_category': 'Computed'} for key in ['one', 'two']
    }
    pairs = [{'pair_id': 'p', 'ene_smiles': 'C=C', 'diene_smiles': 'C=CC=C',
              'record_ids': ['one', 'two']}]
    molecules = assemble_molecules(pairs, rows, {'10.paper/a'})
    assert len(molecules) == 2
    assert all(row['papers'] == ['10.paper/a'] for row in molecules)
    assert all(len(row['record_ids']) == 2 for row in molecules)


def test_site_diagnostics_distinguish_blocked_sites_from_molecule_admission():
    screener = SubstrateScreener(ScreeningRules())
    d = molecular_features('C=C1C=COC1', screener)
    mixed = molecular_features('C=C1C=CC(=O)N1C=CC=C', screener)
    assert d['constrained_endocyclic_exocyclic_diene_site_present']
    assert not d['accepted_diene_site_present']
    assert mixed['constrained_endocyclic_exocyclic_diene_site_present']
    assert mixed['accepted_diene_site_present']


def test_paper_balancing_is_distinct_from_pooled_molecule_prevalence():
    rows = [
        {'role': 'ene', 'source_types': ['Computed'], 'papers': ['large'], 'motif': True},
        {'role': 'ene', 'source_types': ['Computed'], 'papers': ['large'], 'motif': True},
        {'role': 'ene', 'source_types': ['Computed'], 'papers': ['small'], 'motif': False},
    ]
    result = next(row for row in summarize_motifs(rows, ['motif'])
                  if row['role'] == 'ene' and row['source_type'] == 'All')
    assert 66 < result['unique_molecule_percent'] < 67
    assert result['paper_balanced_percent'] == 50
    assert result['papers_with_feature'] == 1
