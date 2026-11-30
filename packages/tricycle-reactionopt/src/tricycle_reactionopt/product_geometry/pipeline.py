"""Generate product-derived TS guesses without reactant coordinate preparation."""

from __future__ import annotations

import inspect
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from rdkit import Chem
from rdkit.Chem.rdChemReactions import ReactionFromSmiles
from rdkit.Chem.rdDistGeom import EmbedMolecule

from .contracts import ProductTransitionStateGuessSet, validate_structure
from .embedding import DEFAULT_PARAMS, suppress_rdkit_logs
from .paths import build_4plus2_product_conformer_set, build_4plus2_product_stretch_path_guesses

if TYPE_CHECKING:
    from ..product_backward import ProductBackwardConfig
    from ..reaction_profile import Reaction, ReactionPathContext


def build_context(reaction: Reaction) -> ReactionPathContext:
    from ..reaction_profile import _add_zero_order_bonds

    context = reaction.build_reaction_path_context()
    parsed = None if reaction._preserve_kekule else ReactionFromSmiles(reaction.reaction_smiles)

    def endpoint(mols: Any) -> Any:
        fragments = [fragment for mol in mols for fragment in Chem.GetMolFrags(mol, asMols=True)]
        merged = Chem.Mol(fragments[0])
        for fragment in fragments[1:]:
            merged = Chem.CombineMols(merged, fragment)
        order = sorted(range(merged.GetNumAtoms()),
                       key=lambda index: merged.GetAtomWithIdx(index).GetAtomMapNum())
        return Chem.RenumberAtoms(merged, order)

    # Reaction templates and the explicit precursor stereo reference are distinct
    # inputs to this algorithm. Preserve reaction-parser bond annotations for seed
    # embedding; the SMILES reference below enforces the specified E/Z constraints.
    reactants = (
        reaction.merged_reactants if parsed is None else endpoint(parsed.GetReactants())
    )
    products = reaction.merged_products if parsed is None else endpoint(parsed.GetProducts())
    context = replace(context, reactants=reactants, products=products,
                      diff_reactants=_add_zero_order_bonds(reactants, reaction.changed_bonds),
                      diff_products=_add_zero_order_bonds(products, reaction.changed_bonds))

    def seed(mol: Any) -> Any:
        result = Chem.Mol(mol)
        result.RemoveAllConformers()
        try:
            with suppress_rdkit_logs():
                EmbedMolecule(result, DEFAULT_PARAMS)
        except Exception as exc:
            logging.getLogger(__name__).debug("Reaction-context embedding failed: %s", exc)
        return result

    # Stereo reference parsing keeps RDKit's normal explicit-H removal semantics;
    # generated structures continue to use the complete mapped explicit-H context.
    reference = (
        Chem.RemoveHs(Chem.Mol(reactants), sanitize=False)
        if reaction._preserve_kekule
        else Chem.MolFromSmiles(reaction.reaction_smiles.split(">", 1)[0])
    )
    order = sorted(
        range(reference.GetNumAtoms()),
        key=lambda index: reference.GetAtomWithIdx(index).GetAtomMapNum(),
    )
    reference = Chem.RenumberAtoms(reference, order)
    return replace(
        context,
        reactants_template=Chem.Mol(context.reactants),
        products_template=seed(context.products),
        reactants_seed=Chem.Mol(context.diff_reactants),
        products_seed=seed(context.diff_products),
        reactants_stereo_reference=reference,
    )


def generate_paths(
    reaction: Reaction,
    config: ProductBackwardConfig,
) -> tuple[ProductTransitionStateGuessSet, dict[str, Any]]:
    context = build_context(reaction)
    product_options = {
        name: parameter.default
        for name, parameter in inspect.signature(
            build_4plus2_product_conformer_set
        ).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    product_options.update(
        force_field=config.force_field,
        product_target_confs=config.target_confs,
        num_threads=config.num_threads,
        max_steps=config.max_steps,
        fmax=config.fmax,
        max_product_confs=config.max_product_confs or config.target_confs,
        product_rms_threshold=config.product_rms_threshold,
    )
    products = build_4plus2_product_conformer_set(context, **product_options)
    if not products.guesses:
        raise ValueError("No product conformer survived")
    if reaction._preserve_kekule:
        # Product embedding may aromaticize spectator rings even though the
        # mapped reaction was parsed with explicit bond orders. Restore the
        # same Kekule graph before topology validation and TS construction.
        def explicit_product(entry: Any) -> Any:
            molecule = Chem.Mol(entry.product)
            Chem.Kekulize(molecule, clearAromaticFlags=True)
            return replace(entry, product=molecule)

        products = replace(
            products,
            guesses=tuple(explicit_product(entry) for entry in products.guesses),
        )
    for pair in products.guesses:
        validate_structure(pair.product, context.products, topology=True)
    ts_options = {
        name: parameter.default
        for name, parameter in inspect.signature(
            build_4plus2_product_stretch_path_guesses
        ).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    ts_options.update(
        force_field=config.force_field,
        ts_rms_threshold=(
            config.product_rms_threshold
            if config.ts_rms_threshold is None
            else config.ts_rms_threshold
        ),
    )
    result = build_4plus2_product_stretch_path_guesses(context, products, **ts_options)
    if not result.guesses:
        raise ValueError("No product-backward path survived geometry/stereo filters")
    for guess in result.guesses:
        validate_structure(guess.product, context.products, topology=True)
        validate_structure(guess.transition_state, context.reactants, topology=False)
    return result, {"products": product_options, "transition_states": ts_options}
