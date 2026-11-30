from __future__ import annotations

import json

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from tricycle_reactionopt.product_geometry import embedding, embedding_bounds


def molecule(smiles: str = "C1=C[C@H]2C[C@H](O)[C@@H]1S2") -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    for index, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(100 + index * 3)
    return mol


@pytest.mark.parametrize("smiles", [
    "C1CCSC1", "c1ccsc1", "C1CCOC1", "c1ccoc1", "C1CC2CCC1S2(=O)=O",
    "C1CCNCC1", "C1CC2CCC1S2.C", "C1=CC2CCC1[S+]2C",
    "C1=C[N+]2(C)CCC1S2", "C1CC2CCC1[N+]2(C)C", "C1CC2CCC1[O+]2C",
    "C1CC2CCC1O2.C", "C1CC2CCC1N2C.C", "c1cc[nH]c1", "C1CO1",
])
def test_unrelated_or_out_of_scope_structures_are_not_modified(smiles):
    assert embedding_bounds.build_bridge_bounds(molecule(smiles), rdDistGeom.ETDGv2()) is None


@pytest.mark.parametrize("smiles", ["C1=CC2CCC1S2", "C1=CN2CCC1S2",
                                    "C1=CC2CCC1O2", "C1=CN2CCC1O2",
                                    "C1=CC2CCC1N2C", "C1=CN2CCC1N2C", "C1=CC2CCC1N2"])
def test_bounds_preserve_bonds_input_and_atom_order_invariance(smiles):
    mol = molecule(smiles)
    original_smiles = Chem.MolToSmiles(mol)
    original_hybridization = [a.GetHybridization() for a in mol.GetAtoms()]
    params = rdDistGeom.ETDGv2()
    original = rdDistGeom.GetMoleculeBoundsMatrix(mol, params)
    bounds, audit = embedding_bounds.build_bridge_bounds(mol, params)
    assert audit["changes"]
    assert len(audit["bridge_elements"]) == len(audit["minimum_bridge_angle_degrees"])
    for first, _, second in audit["bridge_atom_indices"]:
        assert bounds[first, second] <= original[first, second]
    assert Chem.MolToSmiles(mol) == original_smiles
    assert [a.GetHybridization() for a in mol.GetAtoms()] == original_hybridization
    for bond in mol.GetBonds():
        i, j = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        assert bounds[i, j] == original[i, j]
        assert bounds[j, i] == original[j, i]
    order = list(reversed(range(mol.GetNumAtoms())))
    reordered = Chem.RenumberAtoms(mol, order)
    reordered_bounds, _ = embedding_bounds.build_bridge_bounds(reordered, params)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a, b = sorted((order[i], order[j]))
            assert reordered_bounds[i, j] == pytest.approx(bounds[a, b])
            assert reordered_bounds[j, i] == pytest.approx(bounds[b, a])


def test_inconsistent_matrix_is_rejected(monkeypatch):
    monkeypatch.setattr(embedding_bounds.DistanceGeometry, "DoTriangleSmoothing", lambda m: False)
    with pytest.raises(ValueError, match="triangle smoothing"):
        embedding_bounds.build_bridge_bounds(molecule(), rdDistGeom.ETDGv2())


@pytest.mark.parametrize("bridge", ["S2", "O2", "N2C"])
def test_native_last_resort_keeps_stereo_and_records_bounds(monkeypatch, bridge):
    mol = molecule("C1=C[C@H]2C[C@H](O)[C@@H]1" + bridge)
    native = embedding.EmbedMultipleConfs
    calls = 0

    def embed(target, *, numConfs, params):
        nonlocal calls
        calls += 1
        if calls <= 4:
            return ()
        assert params.enforceChirality and not params.useBasicKnowledge
        assert params.useExpTorsionAnglePrefs and params.useRandomCoords
        return native(target, numConfs=numConfs, params=params)

    monkeypatch.setattr(embedding, "EmbedMultipleConfs", embed)
    with embedding.record_embedding_attempts() as records:
        result = embedding.fallback_embed(mol, target_confs=3)
    assert result.GetNumConformers() > 0
    assert all(embedding.check_conformer_isomer_consistency(c, mol) for c in result.GetConformers())
    attempts = json.loads(result.GetProp("EmbeddingAttempts"))
    assert attempts[-1]["method"] == "etdgv2_bridge_bounds"
    assert attempts[-1]["bounds_correction"]["changes"]
    assert records[0]["attempts"] == attempts
    assert mol.GetNumConformers() == 0
    with embedding.record_embedding_attempts() as fresh:
        assert fresh == []


@pytest.mark.parametrize("bridge", ["S2", "O2", "N2C"])
def test_wrong_stereoisomer_is_rejected_after_bounds_recovery(monkeypatch, bridge):
    mol = molecule("C1=C[C@H]2C[C@H](O)[C@@H]1" + bridge)
    params = rdDistGeom.ETDGv2()
    bounds, _ = embedding_bounds.build_bridge_bounds(mol, params)
    params.SetBoundsMat(bounds)
    params.randomSeed = 3407
    params.useRandomCoords = True
    assert rdDistGeom.EmbedMolecule(mol, params) >= 0
    assert embedding.check_conformer_isomer_consistency(mol.GetConformer(), mol)
    reflected = Chem.Conformer(mol.GetConformer())
    coordinates = np.array(reflected.GetPositions())
    coordinates[:, 0] *= -1
    reflected.SetPositions(coordinates)
    calls = 0

    def embed(target, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 5:
            target.AddConformer(reflected, assignId=True)

    monkeypatch.setattr(embedding, "EmbedMultipleConfs", embed)
    result = embedding.fallback_embed(mol, target_confs=1)
    assert result.GetNumConformers() == 0
    assert json.loads(result.GetProp("EmbeddingAttempts"))[-1]["generated"] == 1


@pytest.mark.parametrize('smiles', [
    'NC[C@@H]1[C@H]2C=NN1C[C@H]2CCS(=O)(=O)NC1(CN)CCCC1',
    'CCO[C@H]1C[C@H](NC2CCN(C[C@H]3C[C@@H]4C(C)=NN3[C@@]4(C)c3ccc(OC)cc3)CC2)C1(C)C',
    'C=CCN(CCC#N)C[C@@H]1C[C@@]2(C(=O)OC)C(C(=O)OC)=NN1C2(C)C',
])
def test_carbon_bridge_n_head_recovery_preserves_original_graph_and_stereo(smiles, monkeypatch):
    mol = molecule(smiles)
    original_smiles = Chem.MolToSmiles(mol)
    hybridizations = [a.GetHybridization() for a in mol.GetAtoms()]
    params = rdDistGeom.ETDGv2()
    original = rdDistGeom.GetMoleculeBoundsMatrix(mol, params)
    bounds, audit = embedding_bounds.build_bridge_bounds(mol, params)
    assert audit['bridge_elements'] == ['C']
    assert audit['minimum_bridge_angle_degrees'] == [None]
    assert audit['pyramidal_nitrogen_atom_indices']
    for bond in mol.GetBonds():
        i, j = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        assert bounds[i, j] == original[i, j]
        assert bounds[j, i] == original[j, i]
    order = list(reversed(range(mol.GetNumAtoms())))
    reordered = Chem.RenumberAtoms(mol, order)
    reordered_bounds, _ = embedding_bounds.build_bridge_bounds(reordered, params)
    reordered_original = rdDistGeom.GetMoleculeBoundsMatrix(reordered, params)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a, b = sorted((order[i], order[j]))
            assert reordered_bounds[i, j] == pytest.approx(bounds[a, b])
            # RDKit itself gives some remote amine/H lower bounds different
            # values after renumbering. Such differences must remain unchanged
            # by recovery; all newly corrected intervals must be invariant.
            if abs(reordered_bounds[j, i] - bounds[b, a]) > 1e-6:
                assert bounds[b, a] == original[b, a]
                assert reordered_bounds[j, i] == reordered_original[j, i]
            else:
                assert reordered_bounds[j, i] == pytest.approx(bounds[b, a])
    native = embedding.EmbedMultipleConfs
    calls = 0

    def embed(target, *, numConfs, params):
        nonlocal calls
        calls += 1
        if calls <= 4:
            return ()
        assert params.enforceChirality and not params.useBasicKnowledge
        return native(target, numConfs=numConfs, params=params)

    monkeypatch.setattr(embedding, 'EmbedMultipleConfs', embed)
    recovered = embedding.fallback_embed(mol, target_confs=3)
    assert recovered.GetNumConformers() > 0
    assert all(embedding.check_conformer_isomer_consistency(c, mol) for c in recovered.GetConformers())
    assert Chem.MolToSmiles(mol) == original_smiles
    assert [a.GetHybridization() for a in mol.GetAtoms()] == hybridizations


@pytest.mark.parametrize('smiles', [
    'C1=CC2CCC1C2',       # carbon-only norbornene: no N geometry assumption
    'C1=CC2CCC1N2C',      # existing N bridge is not a carbon bridge
    'C1=NNCCC1',          # no [2.2.1] core
    'C1=N[N+]2(C)CCC1C2', # charged bridgehead
    'C1=NN2CCC1C2.C',     # explicit bounds are unsupported for disconnected graphs
])
def test_carbon_bridge_extension_does_not_expand_to_unrelated_motifs(smiles):
    mol = molecule(smiles)
    if '.' in smiles:
        assert embedding_bounds.build_bridge_bounds(mol, rdDistGeom.ETDGv2()) is None
    else:
        assert not embedding_bounds._carbon_bridges_with_pyramidal_nitrogen(mol)
