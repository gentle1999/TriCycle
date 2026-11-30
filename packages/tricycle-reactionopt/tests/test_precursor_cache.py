from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from tricycle_reactionopt import ProductBackwardConfig
from tricycle_reactionopt.product_geometry import precursors


def mapped(smiles="F[C@H](Cl)Br", offset=1):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(offset + i)
    return mol


def config():
    return ProductBackwardConfig(force_field="uff", target_confs=2, num_threads=1)


def test_cache_reuses_reordered_remapped_substrate_and_validates_coordinates(tmp_path):
    mol = mapped()
    first = precursors.cached_precursor(mol, config(), tmp_path)
    assert first.status == "succeeded" and not first.cache_hit
    second_mol = Chem.RenumberAtoms(mapped(offset=100), list(reversed(range(mol.GetNumAtoms()))))
    second = precursors.cached_precursor(second_mol, config(), tmp_path)
    assert second.cache_hit and second.cache_key == first.cache_key
    assert [a.GetAtomMapNum() for a in second.molecule.GetAtoms()] == [
        a.GetAtomMapNum() for a in second_mol.GetAtoms()]
    np.testing.assert_allclose(first.molecule.GetConformer().GetPositions(),
                               second.molecule.GetConformer().GetPositions()[::-1])
    assert len(list((tmp_path / first.cache_key).glob("attempt-*"))) == 1
    changed = precursors.cached_precursor(mol, replace(config(), fmax=0.02), tmp_path)
    assert changed.cache_key != first.cache_key and not changed.cache_hit
    path = Path(first.cache_entry)
    envelope = json.loads(path.read_text())
    envelope["payload"]["conformers"][0]["positions"][0][0] += 1
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="checksum"):
        precursors.cached_precursor(mol, config(), tmp_path)


def test_identity_separates_stereoisomers_charge_isotopes_and_protocol():
    keys = []
    for smi in ["F[C@H](Cl)Br", "F[C@@H](Cl)Br", "[2H]O", "[H]O", "[OH-]"]:
        smiles, _, _ = precursors._canonical_fragment(mapped(smi))
        keys.append(precursors._digest(precursors._binding(smiles, {"force_field": "uff"}, 2)))
    assert len(set(keys)) == len(keys)
    with pytest.raises(ValueError, match="one connected"):
        precursors._canonical_fragment(mapped("C.C"))


def _cached_in_process(args):
    path, offset = args
    result = precursors.cached_precursor(mapped("C=C", offset), config(), Path(path))
    return os.getpid(), result.cache_key, result.cache_hit, result.status


def test_multiple_processes_compute_one_cache_entry(tmp_path):
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(_cached_in_process, [(str(tmp_path), 1), (str(tmp_path), 100)]))
    assert all(r[3] == "succeeded" for r in results)
    assert len({r[1] for r in results}) == 1
    assert sorted(r[2] for r in results) == [False, True]
    assert len(list((tmp_path / results[0][1]).glob("attempt-*"))) == 1


def test_shared_substrate_reused_between_different_pairs(tmp_path):
    a = precursors.sample_precursors(mapped("C=C.C=CC=C"), config(), tmp_path)
    b = precursors.sample_precursors(mapped("C=C.C=C(C)C=C", 100), config(), tmp_path)
    assert all(r.status == "succeeded" for r in (*a, *b))
    assert not any(r.cache_hit for r in a)
    assert b[0].cache_key == a[0].cache_key and b[0].cache_hit
    assert not b[1].cache_hit
    assert len(list(tmp_path.glob("*/result.json"))) == 3


def test_native_abort_isolated_and_failure_cached(tmp_path, monkeypatch):
    real_run = subprocess.run
    calls = []

    def abort_child(command, **kwargs):
        calls.append(command)
        return real_run([sys.executable, "-c",
                         "import os,resource,signal;resource.setrlimit(resource.RLIMIT_CORE,(0,0));"
                         "os.kill(os.getpid(),signal.SIGABRT)"], **kwargs)

    monkeypatch.setattr(precursors.subprocess, "run", abort_child)
    first = precursors.cached_precursor(mapped("C=C"), config(), tmp_path, max_retries=1)
    second = precursors.cached_precursor(mapped("C=C", 100), config(), tmp_path, max_retries=1)
    assert first.status == second.status == "failed"
    assert "-6" in first.error and second.cache_hit
    assert len(calls) == 2
    assert first.molecule.GetNumConformers() == 0
    assert json.loads(Path(first.cache_entry).read_text())["payload"]["attempt_count"] == 2


def test_precursor_failure_does_not_gate_ts_or_create_combined_pose(tmp_path, monkeypatch):
    from test_product_backward import mapped_da
    from tricycle_reactionopt import Reaction, build_product_backward_profile

    def failed(mol, *args, **kwargs):
        return tuple(precursors.PrecursorSample(Chem.Mol(f), "failed", None, False, None,
                                               "isolated precursor failure")
                     for f in Chem.GetMolFrags(mol, asMols=True))

    monkeypatch.setattr(precursors, "sample_precursors", failed)
    profile = build_product_backward_profile(Reaction.from_rxn_smiles(mapped_da()),
                                             replace(config(), target_confs=1), tmp_path / "native")
    assert profile.transition_states
    assert profile.reactants.GetNumConformers() == 0
    native = json.loads((tmp_path / "native/result.json").read_text())
    assert all(r["status"] == "failed" for r in native["precursors"])
    assert all("reactant" not in r for r in native["paths"])
    profile.save(tmp_path / "export", file_format="both")
    assert not (tmp_path / "export/reactants.xyz").exists()
