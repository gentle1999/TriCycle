from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from rdkit import Chem
from tricycle_core import ExecutionContext, InvalidRequestError
from tricycle_reactionopt import (
    ProductBackwardConfig,
    Reaction,
    ReactionOptPlugin,
    ReactionProfileRequest,
    build_product_backward_profile,
)


def mapped_da() -> str:
    reactant = Chem.AddHs(Chem.MolFromSmiles("C=C.C=CC=C"))
    for index, atom in enumerate(reactant.GetAtoms()):
        atom.SetAtomMapNum(index + 11)
    product = Chem.RWMol(reactant)
    for begin, end in ((0, 1), (2, 3), (4, 5)):
        product.GetBondBetweenAtoms(begin, end).SetBondType(Chem.BondType.SINGLE)
    product.GetBondBetweenAtoms(3, 4).SetBondType(Chem.BondType.DOUBLE)
    product.AddBond(0, 2, Chem.BondType.SINGLE)
    product.AddBond(1, 5, Chem.BondType.SINGLE)
    Chem.SanitizeMol(product)
    return Chem.MolToSmiles(reactant) + ">>" + Chem.MolToSmiles(product)


def test_explicit_mode_round_trip_and_offline_plan(tmp_path: Path) -> None:
    request = ReactionProfileRequest(
        mapped_da(),
        ts_method="product-backward",
        output_dir=str(tmp_path / "profile"),
        product_backward={"target_confs": 1},
    )
    assert ReactionProfileRequest.from_mapping(request.to_dict()) == request
    with patch("subprocess.run", side_effect=AssertionError("dry run executed a process")):
        plan = ReactionOptPlugin().plan_profile(request, ExecutionContext("test"))
    assert plan.metadata["rits_job_count"] == 0
    assert plan.parameters["product_backward"]["reaction_path_mode"] == "stretch"
    assert plan.inputs == ()
    assert not (tmp_path / "profile").exists()


@pytest.mark.parametrize(
    "values",
    [
        {"ts_method": "fallback"},
        {"ts_method": "product-backward", "product_backward": {"python_executable": "python"}},
        {"product_backward": {"target_confs": 1}},
        {"ts_method": "product-backward", "product_backward": {"optimize_reactant_endpoints": True}},
        {"ts_method": "product-backward", "rits": {"n_samples": 1}},
        {"ts_method": "product-backward", "sampling": {"target_conformers": 1}},
        {"ts_method": "product-backward", "product_backward": {"reaction_path_mode": "autoneb"}},
        {"ts_method": "product-backward", "product_backward": {"target_confs": True}},
        {"ts_method": "product-backward", "product_backward": {"fmax": float("nan")}},
    ],
)
def test_reject_ambiguous_or_invalid_protocol(values: dict) -> None:
    with pytest.raises(InvalidRequestError):
        ReactionProfileRequest.from_mapping({"reaction_smiles": mapped_da(), **values})


@pytest.mark.skipif(
    not all(importlib.util.find_spec(name) for name in ("ase", "gfnff")),
    reason="requires product-backward chemistry extra",
)
def test_failure_preserves_request_log_and_refuses_overwrite(tmp_path: Path) -> None:
    run_dir = tmp_path / "failed"
    with (
        patch(
            "tricycle_reactionopt.product_geometry.pipeline.generate_paths",
            side_effect=ValueError("geometry rejected"),
        ),
        pytest.raises(InvalidRequestError, match="generation failed"),
    ):
        build_product_backward_profile(
            Reaction.from_rxn_smiles(mapped_da()), ProductBackwardConfig(), run_dir
        )
    assert (run_dir / "request.json").is_file()
    assert json.loads((run_dir / "embedding.json").read_text()) == []
    assert "geometry rejected" in (run_dir / "execution.log").read_text()
    with pytest.raises(FileExistsError):
        build_product_backward_profile(
            Reaction.from_rxn_smiles(mapped_da()), ProductBackwardConfig(), run_dir
        )


@pytest.mark.skipif(
    not all(importlib.util.find_spec(name) for name in ("ase", "gfnff")),
    reason="requires product-backward chemistry extra",
)
def test_native_product_backward_through_application(tmp_path: Path) -> None:
    from tricycle_agent.bootstrap import create_capability_catalog
    from tricycle_agent.execution import CapabilityDispatcher

    request = ReactionProfileRequest(
        mapped_da(),
        ts_method="product-backward",
        output_dir=str(tmp_path / "profile"),
        product_backward={"target_confs": 1, "num_threads": 1},
    )
    result = CapabilityDispatcher(create_capability_catalog()).execute(
        "reactionopt.profile",
        request.to_dict(),
        ExecutionContext("native-product-backward", workdir=tmp_path, dry_run=False),
        confirm=True,
    )
    assert result.metadata["transition_state_conformer_count"] >= 1
    native = json.loads((tmp_path / "profile/product-backward/result.json").read_text())
    assert isinstance(json.loads((tmp_path / "profile/product-backward/embedding.json").read_text()), list)
    reaction = Reaction.from_rxn_smiles(request.reaction_smiles)
    assert len(native["precursors"]) == 2
    assert all(r["status"] == "succeeded" for r in native["precursors"])
    assert not (tmp_path / "profile/reactants.xyz").exists()
    for path in native["paths"]:
        assert "reactant" not in path
        for role in ("product", "transition_state"):
            assert path[role]["atom_maps"] == list(reaction.atom_map_numbers)
            assert np.isfinite(path[role]["positions"]).all()
        product = np.asarray(path["product"]["positions"])
        ts = np.asarray(path["transition_state"]["positions"])
        new_sigma_bonds = [
            (begin, end)
            for begin, end in reaction.forming_bonds
            if reaction.reactants_bond_matrix[begin, end] == 0
        ]
        assert len(new_sigma_bonds) == 2
        for begin, end in new_sigma_bonds:
            product_distance = np.linalg.norm(product[begin] - product[end])
            ts_distance = np.linalg.norm(ts[begin] - ts[end])
            assert ts_distance > product_distance + 0.3
            assert 1.8 < ts_distance < 2.8
    assert (tmp_path / "profile/transition_states.xyz").is_file()
    metadata = result.metadata["metadata"]
    assert metadata["ts_sampling"] == "product-backward"
    assert metadata["parameters"]["force_field"] == "gfnff"
    assert metadata["parameters"]["add_hs"] is False
    assert "not TS energies" in metadata["energy_semantics"]
