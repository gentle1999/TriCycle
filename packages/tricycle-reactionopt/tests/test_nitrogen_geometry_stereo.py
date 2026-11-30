from __future__ import annotations

import json

import numpy as np
import pytest
from rdkit import Chem
from tricycle_reactionopt import (
    DielsAlderEnumerationRequest,
    DielsAlderSubstratePair,
    Reaction,
    enumerate_diels_alder_reactions,
)
from tricycle_reactionopt.product_geometry import boat
from tricycle_reactionopt.product_geometry.geometry import detect_4plus2_topology
from tricycle_reactionopt.product_geometry.pipeline import build_context
from tricycle_reactionopt.product_geometry.stereo import (
    _boat_ring_target_variants,
    _core_nitrogen_handedness_constraints,
    _labile_core_nitrogens,
    _temporary_nitrogen_stereo_variants,
    filter_conformers_by_target_isomer,
)


@pytest.fixture
def nitrogen_context():
    row = enumerate_diels_alder_reactions(DielsAlderEnumerationRequest((
        DielsAlderSubstratePair('C=C', 'Cn1ccnn1'),
    ))).candidates[0]
    context = build_context(Reaction.from_rxn_smiles(row['mapped_reaction_smiles']))
    return context, detect_4plus2_topology(context)


def test_temporary_n_orientations_preserve_identity_and_total_budget(nitrogen_context):
    context, topology = nitrogen_context
    mol = context.products
    nitrogen = _labile_core_nitrogens(mol, topology)
    assert len(nitrogen) == 2
    original = Chem.MolToSmiles(mol)
    for budget in (1, 3, 4, 10):
        variants = _temporary_nitrogen_stereo_variants(mol, topology, budget)
        assert sum(n for _, n in variants) == budget
        assert len(variants) == min(4, budget)
        for variant, _ in variants:
            for a in mol.GetAtoms():
                b = variant.GetAtomWithIdx(a.GetIdx())
                assert a.GetAtomMapNum() == b.GetAtomMapNum()
                if a.GetIdx() in nitrogen:
                    assert b.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                else:
                    assert b.GetChiralTag() == a.GetChiralTag()
    assert Chem.MolToSmiles(mol) == original
    assert all(mol.GetAtomWithIdx(i).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
               for i in nitrogen)


def test_nitrogen_scope_preserves_explicit_stereo_and_excludes_charge(nitrogen_context):
    context, topology = nitrogen_context
    mol = Chem.Mol(context.products)
    nitrogen = _labile_core_nitrogens(mol, topology)
    mol.GetAtomWithIdx(nitrogen[0]).SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    mol.GetAtomWithIdx(nitrogen[1]).SetFormalCharge(1)
    assert not _labile_core_nitrogens(mol, topology)
    variants = _temporary_nitrogen_stereo_variants(mol, topology, 4)
    assert len(variants) == 1 and variants[0][1] == 4
    assert variants[0][0].GetAtomWithIdx(nitrogen[0]).GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW


def test_native_boat_nitrogen_proposals_restore_original_tags(nitrogen_context):
    context, topology = nitrogen_context
    mol = context.products
    generated = boat._boat_bounds_embed_seed_pool(
        mol, topology, _boat_ring_target_variants()[0], number_of_conformers=4,
        bounds_tolerance=0.08, precursor_reference=context.reactants_stereo_reference,
        num_threads=1,
    )
    assert generated.GetNumConformers() > 0
    accepted = filter_conformers_by_target_isomer(generated, mol)
    assert accepted.GetNumConformers() == generated.GetNumConformers()
    assert [a.GetChiralTag() for a in generated.GetAtoms()] == [a.GetChiralTag() for a in mol.GetAtoms()]
    for conf in generated.GetConformers():
        receipt = json.loads(conf.GetProp('TemporaryNitrogenStereo'))
        assert receipt['total_conformer_budget'] == 4
        assert len(receipt['atom_maps']) == 2
    branch = Chem.Mol(generated)
    first = Chem.Conformer(generated.GetConformer(0))
    branch.RemoveAllConformers()
    branch.AddConformer(first)
    constraints = _core_nitrogen_handedness_constraints(
        branch, topology, tolerance=20.0, force_constant=0.5,
    )
    assert constraints
    n = set(_labile_core_nitrogens(branch, topology))
    assert n <= {c.atoms[1] for c in constraints}
    reflected = Chem.Mol(branch)
    positions = np.array(reflected.GetConformer().GetPositions())
    positions[:, 0] *= -1
    reflected.GetConformer().SetPositions(positions)
    opposite = _core_nitrogen_handedness_constraints(
        reflected, topology, tolerance=20.0, force_constant=0.5,
    )
    for first, second in zip(constraints, opposite, strict=True):
        assert first.atoms == second.atoms
        assert second.target == pytest.approx(-first.target)
        assert first.tolerance < min(abs(first.target), 180 - abs(first.target))


def test_invalid_carbon_handedness_is_not_used_as_nitrogen_seed(nitrogen_context, monkeypatch):
    context, topology = nitrogen_context
    mol = Chem.Mol(context.products_template)
    assert mol.GetNumConformers()

    def empty(target, reference):
        result = Chem.Mol(target)
        result.RemoveAllConformers()
        return result

    monkeypatch.setattr(boat, 'filter_conformers_by_target_isomer', empty)
    monkeypatch.setattr(boat, '_boat_bounds_embed_seed_pool', lambda *a, **k: Chem.Mol(mol))
    result = boat._boat_core_constrained_embed_seed_pool(mol, topology, _boat_ring_target_variants()[0])
    assert result.GetNumConformers() == 0
