"""Structural strata retain site context and distinct stereoisomer identities."""

import pytest
from rdkit import Chem
from tricycle_reactionopt.substrate_classes import SubstrateClassifier, class_catalog


@pytest.fixture(scope='module')
def classifier():
    return SubstrateClassifier()


def test_catalog_contains_declared_complete_cross_product():
    rows = class_catalog()
    assert len(rows) == len({row['class_id'] for row in rows}) == 792
    assert sum(row['role'] == 'ene' for row in rows) == 72
    assert sum(row['role'] == 'diene' for row in rows) == 720


@pytest.mark.parametrize(('smiles', 'values', 'ring', 'extra'), [
    ('C=C', (0, 0), 'acyclic', 0),
    ('C=CC', (0, 1), 'acyclic', 1),
    ('C=C(C)C', (0, 2), 'acyclic', 2),
    ('C/C=C/C', (1, 1), 'acyclic', 2),
    ('CC=C(C)C', (1, 2), 'acyclic', 3),
    ('CC(C)=C(C)C', (2, 2), 'acyclic', 4),
    ('C1=CCCCC1', (1, 1), 'endocyclic', 0),
    ('C=C1CCCCC1', (0, 2), 'exocyclic', 0),
    ('C1CCC(=C2CCCCC2)CC1', (2, 2), 'inter_ring', 0),
])
def test_ene_substitution_and_ring_continuation_are_separate(classifier, smiles, values, ring, extra):
    result = classifier.classify(smiles, 'ene')
    assert result.substitution_counts == values
    assert result.ring_topology == ring
    assert result.extra_substitution_total == extra


@pytest.mark.parametrize(('smiles', 'mask', 'common'), [
    ('C=CC=C', '000', None),
    ('C=CC1=CCCCC1', '001', None),
    ('C=C1C(=C)CCCC1', '010', None),
    ('C=C1CCC[C@H]2C1=NN[C@@H]2C', '011', None),
    ('C1CCC=C(C1)C2=CCCCC2', '101', None),
    ('C1C=CC=C1', '111', 5),
])
def test_all_six_admitted_diene_ring_topologies(classifier, smiles, mask, common):
    result = classifier.classify(smiles, 'diene')
    assert result.ring_topology == mask
    assert result.common_diene_ring_size == common


def test_cross_ring_011_class_preserves_the_same_ring_admission_boundary(classifier):
    smiles = 'C=C1CCC[C@H]2C1=NN[C@@H]2C'
    assert classifier.screener.evaluate(smiles).diene_reason == 'accepted'
    baseline = classifier.classify(smiles, 'diene')
    assert baseline.ring_topology == '011'
    mol = Chem.MolFromSmiles(smiles)
    reordered = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    assert classifier.classify(Chem.MolToSmiles(reordered, canonical=False), 'diene').class_id == baseline.class_id
    # A terminal double bond in the same ring as the central bond is still blocked.
    assert classifier.screener.evaluate('C=C1C=CCCC1').diene_reason != 'accepted'


def test_hydrogens_atom_numbering_and_reverse_paths_do_not_change_class(classifier):
    smiles = 'C=C/C=C/c1ccccc1'
    molecule = Chem.MolFromSmiles(smiles)
    baseline = classifier.classify(smiles, 'diene')
    assert 'carbon_aromatic_ring_attached' in baseline.local_functional_tags
    for mol in [Chem.AddHs(molecule), Chem.RenumberAtoms(
            molecule, list(reversed(range(molecule.GetNumAtoms()))))]:
        result = classifier.classify(Chem.MolToSmiles(mol, canonical=False), 'diene')
        assert result.class_id == baseline.class_id
        assert result.extra_substitution_total == baseline.extra_substitution_total


def test_cumulated_and_aromatic_centers_remain_classified(classifier):
    assert classifier.classify('C=C=C', 'ene').cumulated_core
    furan = classifier.classify('c1ccoc1', 'diene')
    assert furan.aromatic_core
    assert furan.common_diene_ring_size == 5
    assert furan.site_ring_system_elements == ('C', 'O')
    assert 'furan' in furan.chemical_family_tags


def test_symmetry_equivalent_multiple_handles_have_one_class(classifier):
    result = classifier.classify('C=CC(C=C)C=C', 'ene')
    assert result.equivalent_raw_sites == 3
    assert result.substitution_counts == (0, 1)


def test_stereo_is_retained_without_splitting_primary_structural_class(classifier):
    e = classifier.classify('C/C=C/C', 'ene')
    z = classifier.classify('C/C=C\\C', 'ene')
    assert e.class_id == z.class_id
    assert e.site_bond_stereo != z.site_bond_stereo
    r = classifier.classify('C=C[C@H](F)Cl', 'ene')
    s = classifier.classify('C=C[C@@H](F)Cl', 'ene')
    assert r.class_id == s.class_id
    assert r.specified_atom_stereo != s.specified_atom_stereo


def test_functional_tags_are_local_and_do_not_reuse_core_atoms(classifier):
    assert 'nitrile' in classifier.classify('C=CC#N', 'ene').local_functional_tags
    assert 'oxygen_attached' not in classifier.classify('C=CCCO', 'ene').local_functional_tags
    assert 'nitrogen_attached' not in classifier.classify('C=NC=N', 'diene').local_functional_tags
    result = classifier.classify('O=C1NC(=O)C=C1', 'ene')
    assert 'maleimide' in result.chemical_family_tags
    assert result.extra_substitution_total == 0


def test_wrong_role_or_multiple_inequivalent_sites_fails(classifier):
    with pytest.raises(ValueError, match='exactly one'):
        classifier.classify('C=CC=C', 'ene')
    with pytest.raises(ValueError, match='exactly one'):
        classifier.classify('c1nncnn1', 'diene')
