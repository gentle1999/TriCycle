from __future__ import annotations

import json

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdDistGeom import EmbedMolecule
from tricycle_reactionopt.product_geometry import embedding


def chiral_seed() -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles("F[C@](Cl)(Br)I"))
    for index, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(index + 1)
    assert EmbedMolecule(mol, embedding.DEFAULT_PARAMS) == 0
    assert embedding.check_conformer_isomer_consistency(mol.GetConformer(), mol)
    return mol


def test_random_retry_rejects_wrong_stereo_without_mutating_input(monkeypatch) -> None:
    mol = chiral_seed()
    original_positions = mol.GetConformer().GetPositions().copy()
    params = embedding._copy_embed_params(embedding.DEFAULT_PARAMS)
    params.numThreads = 3
    seen = []

    def embed(target, *, numConfs, params):
        seen.append((params.useRandomCoords, params.randomSeed, params.numThreads))
        assert params.enforceChirality
        assert params.maxIterations == embedding.DEFAULT_PARAMS.maxIterations
        assert params.useExpTorsionAnglePrefs
        assert params.useBasicKnowledge is (not params.useRandomCoords)
        if params.useRandomCoords:
            assert not params.useSmallRingTorsions
            assert not params.useMacrocycleTorsions
        conf = Chem.Conformer(mol.GetConformer())
        if not params.useRandomCoords:
            mirrored = original_positions.copy()
            mirrored[:, 0] *= -1
            conf.SetPositions(mirrored)
        target.AddConformer(conf, assignId=True)

    monkeypatch.setattr(embedding, "EmbedMultipleConfs", embed)
    result = embedding.fallback_embed(mol, params=params, target_confs=1, num_threads=1)
    assert seen == [(False, params.randomSeed, 1), (True, params.randomSeed, 1)]
    assert result.GetNumConformers() == 1
    assert embedding.check_conformer_isomer_consistency(result.GetConformer(), mol)
    assert [a.GetAtomMapNum() for a in result.GetAtoms()] == list(range(1, 6))
    attempts = json.loads(result.GetProp("EmbeddingAttempts"))
    assert [(a["generated"], a["accepted"]) for a in attempts] == [(1, 0), (1, 1)]
    assert [a["use_basic_knowledge"] for a in attempts] == [True, False]
    assert params.numThreads == 3
    assert not params.useRandomCoords
    assert not embedding.DEFAULT_PARAMS.useRandomCoords
    np.testing.assert_array_equal(mol.GetConformer().GetPositions(), original_positions)


def test_embedding_exception_cannot_reuse_input_coordinates(monkeypatch) -> None:
    mol = chiral_seed()

    def fail(*args, **kwargs):
        raise ValueError("synthetic embedding failure")

    monkeypatch.setattr(embedding, "EmbedMultipleConfs", fail)
    result = embedding.fallback_embed(mol, target_confs=1)
    assert result.GetNumConformers() == 0
    assert mol.GetNumConformers() == 1
    attempts = json.loads(result.GetProp("EmbeddingAttempts"))
    assert len(attempts) == 4
    assert all(a["generated"] == a["accepted"] == 0 for a in attempts)
    assert all("synthetic embedding failure" in a["error"] for a in attempts)
    assert all(not a["use_basic_knowledge"] for a in attempts[1:])
    assert all(a["use_exp_torsion_angle_prefs"] for a in attempts)


@pytest.mark.parametrize("success_at", [0, 2, 3])
def test_default_fast_path_and_legacy_fallbacks_remain_available(monkeypatch, success_at) -> None:
    mol = chiral_seed()
    calls = []

    def embed(target, *, numConfs, params):
        calls.append(params.useRandomCoords)
        if len(calls) - 1 == success_at:
            target.AddConformer(Chem.Conformer(mol.GetConformer()), assignId=True)

    monkeypatch.setattr(embedding, "EmbedMultipleConfs", embed)
    result = embedding.fallback_embed(mol, target_confs=1)
    assert result.GetNumConformers() == 1
    assert calls == [False, True, False, False][:success_at + 1]


def test_native_random_embedding_preserves_mapped_stereochemistry(monkeypatch) -> None:
    mol = chiral_seed()
    mol.RemoveAllConformers()
    native = embedding.EmbedMultipleConfs

    def require_random(target, *, numConfs, params):
        if params.useRandomCoords:
            return native(target, numConfs=numConfs, params=params)
        return ()

    monkeypatch.setattr(embedding, "EmbedMultipleConfs", require_random)
    result = embedding.fallback_embed(mol, target_confs=2, num_threads=1)
    assert result.GetNumConformers() > 0
    assert all(embedding.check_conformer_isomer_consistency(c, mol)
               for c in result.GetConformers())
    attempt = json.loads(result.GetProp("EmbeddingAttempts"))[-1]
    assert attempt["method"] == "etdgv2_random_coordinates"
    assert not attempt["use_basic_knowledge"]
