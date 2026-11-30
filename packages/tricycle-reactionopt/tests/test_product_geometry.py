from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from rdkit import Chem

pytest.importorskip("ase")
pytest.importorskip("gfnff")

from tricycle_reactionopt import (  # noqa: E402
    DielsAlderEnumerationRequest,
    DielsAlderSubstratePair,
    ProductBackwardConfig,
    Reaction,
    enumerate_diels_alder_reactions,
)
from tricycle_reactionopt.product_geometry.contracts import (  # noqa: E402
    ProductTransitionStateGuess,
    validate_structure,
)
from tricycle_reactionopt.product_geometry.force_fields import (  # noqa: E402
    ConstraintAtoms,
    GeometricConstraint,
    _angle_restraint_energy_forces,
    _dihedral_restraint_energy_forces,
    _distance_restraint_energy_forces,
)
from tricycle_reactionopt.product_geometry.geometry import detect_4plus2_topology  # noqa: E402
from tricycle_reactionopt.product_geometry.paths import (  # noqa: E402
    _prune_path_guesses_by_transition_state_rms,
)
from tricycle_reactionopt.product_geometry.pipeline import (  # noqa: E402
    build_context,
    generate_paths,
)
from tricycle_reactionopt.product_geometry.sampling import (
    stretch_4plus2_forming_bonds,  # noqa: E402
)
from tricycle_reactionopt.product_geometry.stereo import (  # noqa: E402
    _conformer_matches_target_isomer,
)


def reaction(ene: str = "C=C", diene: str = "C=CC=C") -> Reaction:
    rows = enumerate_diels_alder_reactions(DielsAlderEnumerationRequest(
        (DielsAlderSubstratePair(ene, diene),)
    )).candidates
    return Reaction.from_rxn_smiles(rows[0]["mapped_reaction_smiles"])


def test_stretch_targets_and_preserves_heavy_fragment_shapes() -> None:
    context = build_context(reaction())
    topology = detect_4plus2_topology(context)
    product = context.products_template
    initial = product.GetConformer().GetPositions().copy()
    ts = stretch_4plus2_forming_bonds(product, topology, force_field="uff", energy=3.0,
                                    converged=False, role="transition-state")
    positions = ts.GetConformer().GetPositions()
    for first, second in topology.forming_bonds:
        target = 1.4 * np.linalg.norm(initial[first] - initial[second]) + 0.04
        assert np.linalg.norm(positions[first] - positions[second]) == pytest.approx(target, abs=1e-6)
    for indices in (topology.diene_atoms, topology.dienophile_atoms):
        before = initial[list(indices)]
        after = positions[list(indices)]
        np.testing.assert_allclose(np.linalg.norm(before[:, None] - before, axis=-1),
                                   np.linalg.norm(after[:, None] - after, axis=-1), atol=1e-10)
    np.testing.assert_array_equal(product.GetConformer().GetPositions(), initial)
    assert ts.GetConformer().GetDoubleProp("Energy") == 3.0
    assert not ts.GetConformer().GetBoolProp("Converged")


def test_topology_rejects_identity_reaction() -> None:
    smi = "[C:1]([H:2])([H:3])([H:4])[H:5]"
    with pytest.raises(ValueError, match="two newly formed"):
        detect_4plus2_topology(Reaction.from_rxn_smiles(smi + ">>" + smi).build_reaction_path_context())


def test_product_backward_preserves_explicit_kekule_phase_for_annulene() -> None:
    row = enumerate_diels_alder_reactions(DielsAlderEnumerationRequest(
        (DielsAlderSubstratePair("C=C", "c1ccccccccccccccccc1"),)
    )).candidates[0]
    reactants_text = row["mapped_reaction_smiles"].split(">>", 1)[0]
    assert "c" not in reactants_text
    reaction = Reaction.from_rxn_smiles(
        row["mapped_reaction_smiles"], preserve_kekule=True
    )
    context = build_context(reaction)
    topology = detect_4plus2_topology(context)
    orders = tuple(
        context.reactants.GetBondBetweenAtoms(first, second).GetBondTypeAsDouble()
        for first, second in zip(topology.diene_atoms, topology.diene_atoms[1:], strict=False)
    )
    assert orders == (2.0, 1.0, 2.0)
    assert not any(atom.GetIsAromatic() for atom in context.reactants.GetAtoms())
    assert not any(atom.GetIsAromatic() for atom in context.reactants_stereo_reference.GetAtoms())


def test_product_backward_keeps_spectator_aryl_ring_explicit() -> None:
    row = enumerate_diels_alder_reactions(DielsAlderEnumerationRequest(
        (DielsAlderSubstratePair("C=Cc1ccccc1", "C=CC=C"),)
    )).candidates[0]
    mapped = Reaction.from_rxn_smiles(
        row["mapped_reaction_smiles"], preserve_kekule=True
    )
    generated, _ = generate_paths(
        mapped, ProductBackwardConfig(target_confs=2, num_threads=1)
    )
    assert generated.guesses
    for guess in generated.guesses:
        assert not any(atom.GetIsAromatic() for atom in guess.product.GetAtoms())
        assert not any(atom.GetIsAromatic() for atom in guess.transition_state.GetAtoms())
        validate_structure(guess.product, mapped.merged_products, topology=True)


@pytest.mark.parametrize("ene,diene", [("F/C=C/F", "C=CC=C"), ("C=C", "C/C=C/C=C/C")])
def test_stereo_and_path_deduplication(ene: str, diene: str) -> None:
    rxn = reaction(ene, diene)
    generated, _ = generate_paths(rxn, ProductBackwardConfig(target_confs=2, num_threads=1))
    assert generated.guesses
    for guess in generated.guesses:
        assert _conformer_matches_target_isomer(guess.product.GetConformer(), rxn.merged_products)
    guess = generated.guesses[0]
    shifted = Chem.Mol(guess.transition_state)
    shifted.GetConformer().SetPositions(shifted.GetConformer().GetPositions() + 10.0)
    clone = ProductTransitionStateGuess(shifted, guess.product)
    assert len(_prune_path_guesses_by_transition_state_rms(
        (guess, clone), rms_threshold=0.5, directional_hydrogen_angle_threshold=60.0,
    )) == 1


def test_invalid_coordinates_and_mapping_are_rejected() -> None:
    rxn = reaction()
    generated, _ = generate_paths(rxn, ProductBackwardConfig(target_confs=1, num_threads=1))
    mol = Chem.Mol(generated.guesses[0].product)
    positions = mol.GetConformer().GetPositions()
    positions[0, 0] = float("nan")
    mol.GetConformer().SetPositions(positions)
    with pytest.raises(ValueError, match="nonfinite"):
        validate_structure(mol, rxn.merged_products, topology=True)
    mol = Chem.Mol(generated.guesses[0].product)
    mol.GetAtomWithIdx(0).SetAtomMapNum(9999)
    with pytest.raises(ValueError, match="identity"):
        validate_structure(mol, rxn.merged_products, topology=True)


def test_empty_product_seed_is_reported_before_geometry_sampling(monkeypatch) -> None:
    from tricycle_reactionopt.product_geometry import sampling

    context = build_context(reaction())
    empty = Chem.Mol(context.products_seed)
    empty.RemoveAllConformers()
    empty.SetProp("EmbeddingAttempts", '[{"generated": 0, "accepted": 0}]')
    monkeypatch.setattr(sampling, "_ensure_conformer_pool", lambda *a, **k: empty)

    def unexpected(*args, **kwargs):
        pytest.fail("Empty embedding must not reach boat sampling")

    monkeypatch.setattr(sampling, "_build_product_boat_seed_pool", unexpected)
    with pytest.raises(ValueError, match='initial product conformer.*"generated": 0'):
        sampling.build_4plus2_product_conformers(
            context, detect_4plus2_topology(context), force_field="gfnff",
            target_confs=1, num_threads=1, max_steps=200, fmax=0.01, max_confs=1,
        )


def test_empty_product_pool_is_not_retried_with_identical_parameters(monkeypatch) -> None:
    from tricycle_reactionopt.product_geometry import paths

    context = build_context(reaction())
    calls = []

    def empty_product(*args, **kwargs):
        calls.append(kwargs)
        result = Chem.Mol(context.products_seed)
        result.RemoveAllConformers()
        return result

    monkeypatch.setattr(paths, "build_4plus2_product_conformers", empty_product)
    with pytest.raises(ValueError, match="fixed-core sampling filters"):
        paths.build_4plus2_product_conformer_set(context)
    assert len(calls) == 1


@pytest.mark.parametrize("calculator,atoms,lower,upper", [
    (_distance_restraint_energy_forces, (0, 1), 0.7, 0.9),
    (_angle_restraint_energy_forces, (0, 1, 2), 60.0, 70.0),
    (_dihedral_restraint_energy_forces, (0, 1, 2, 3), 5.0, 10.0),
])
def test_restraint_forces_match_energy_gradient(
    calculator: Callable[..., Any], atoms: ConstraintAtoms, lower: float, upper: float,
) -> None:
    positions = np.array([[0.0, 0.1, 0.2], [1.5, 0.0, 0.0],
                          [2.1, 1.2, 0.3], [3.3, 1.7, 1.1]])
    constraint = GeometricConstraint(atoms, lower=lower, upper=upper, force_constant=0.5)
    energy, forces = calculator(positions, constraint, lower, upper)
    assert energy > 0.0
    epsilon = 1e-6
    gradient = np.zeros_like(positions)
    for atom in range(len(positions)):
        for axis in range(3):
            plus, minus = positions.copy(), positions.copy()
            plus[atom, axis] += epsilon
            minus[atom, axis] -= epsilon
            gradient[atom, axis] = (calculator(plus, constraint, lower, upper)[0]
                                    - calculator(minus, constraint, lower, upper)[0]) / (2 * epsilon)
    np.testing.assert_allclose(forces, -gradient, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-10)
