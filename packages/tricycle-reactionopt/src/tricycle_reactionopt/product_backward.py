"""Product-derived TS profiles with separately cached precursor ensembles."""

from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import traceback
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tricycle_core import InvalidRequestError

from .product_geometry.bindings import implementation_binding

if TYPE_CHECKING:
    from .reaction_profile import Reaction, ReactionProfile


@dataclass(frozen=True, slots=True)
class ProductBackwardConfig:
    force_field: str = "gfnff"
    target_confs: int = 10
    num_threads: int = 4
    max_steps: int = 200
    fmax: float = 0.01
    max_product_confs: int | None = None
    product_rms_threshold: float = 0.5
    ts_rms_threshold: float | None = None
    precursor_cache_dir: str | None = None

    def __post_init__(self) -> None:
        if self.force_field not in {"uff", "mmff94", "gfnff"}:
            raise InvalidRequestError("invalid product_backward.force_field")
        for key in ("target_confs", "num_threads", "max_steps", "max_product_confs"):
            value = getattr(self, key)
            if value is None and key == "max_product_confs":
                continue
            if type(value) is not int or value < 1:
                raise InvalidRequestError(f"product_backward.{key} must be a positive integer")
        for key in ("fmax", "product_rms_threshold", "ts_rms_threshold"):
            value = getattr(self, key)
            if value is None and key == "ts_rms_threshold":
                continue
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (key == "fmax" and value == 0)
            ):
                raise InvalidRequestError(f"invalid product_backward.{key}")
        if self.precursor_cache_dir is not None and (
            not isinstance(self.precursor_cache_dir, str) or not self.precursor_cache_dir.strip()
        ):
            raise InvalidRequestError("product_backward.precursor_cache_dir must be a nonempty path")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> ProductBackwardConfig:
        if not isinstance(payload, Mapping):
            raise InvalidRequestError("product_backward must be a table")
        unknown = set(payload) - set(cls.__dataclass_fields__)
        if unknown:
            raise InvalidRequestError(
                f"unknown product_backward fields: {', '.join(sorted(unknown))}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def parameters(self) -> dict[str, Any]:
        values = self.to_dict()
        # The profile boundary already requires all hydrogens to be mapped.
        return {**values, "add_hs": False, "reaction_path_mode": "stretch"}



def _json_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_product_backward_profile(
    reaction: Reaction,
    config: ProductBackwardConfig,
    run_dir: Path,
) -> ReactionProfile:
    """Generate product-derived TS geometries and independent precursor ensembles."""
    from rdkit import Chem

    from .reaction_profile import (
        Reaction,
        ReactionProfile,
        TransitionStateConformer,
        TransitionStateConformerSet,
    )

    if not reaction._preserve_kekule:
        reaction = Reaction.from_rxn_smiles(reaction.reaction_smiles, preserve_kekule=True)
    run_dir.mkdir(parents=True, exist_ok=False)
    binding = implementation_binding()
    (run_dir / "request.json").write_text(
        json.dumps(
            {
                "reaction_smiles": reaction.reaction_smiles,
                "parameters": config.parameters(),
                "implementation": binding,
            },
            indent=2,
        )
        + "\n"
    )
    try:
        from .product_geometry.embedding import record_embedding_attempts
        from .product_geometry.pipeline import generate_paths
        from .product_geometry.precursors import sample_precursors
        from .reaction_profile import _write_structure

        cache_dir = Path(config.precursor_cache_dir) if config.precursor_cache_dir else (
            run_dir.parent / "precursor-cache"
        )
        precursors = sample_precursors(reaction.merged_reactants, config, cache_dir)
        precursor_records = [sample.to_record() for sample in precursors]
        (run_dir / "precursors.json").write_text(
            json.dumps(precursor_records, indent=2, allow_nan=False) + "\n"
        )
        for index, sample in enumerate(precursors):
            if sample.status == "succeeded":
                for suffix in ("xyz", "sdf"):
                    _write_structure(sample.molecule, run_dir / "precursors" / f"{index:03d}.{suffix}",
                                     suffix)

        with record_embedding_attempts() as embedding_records:
            try:
                result, resolved_parameters = generate_paths(reaction, config)
            finally:
                (run_dir / "embedding.json").write_text(
                    json.dumps(embedding_records, indent=2, allow_nan=False) + "\n"
                )
        runtime = {
            "python": platform.python_version(),
            **{
                name: importlib.metadata.version(name)
                for name in ("rdkit", "numpy", "ase", "gfnff", "joblib")
            },
        }

        def structure(mol: Any) -> dict[str, Any]:
            return {
                "atom_maps": [a.GetAtomMapNum() for a in mol.GetAtoms()],
                "atomic_numbers": [a.GetAtomicNum() for a in mol.GetAtoms()],
                "positions": mol.GetConformer().GetPositions().tolist(),
                "properties": mol.GetConformer().GetPropsAsDict(),
            }

        native = _json_value(
            {
                "implementation": binding,
                "runtime": runtime,
                "parameters": config.parameters(),
                "resolved_parameters": resolved_parameters,
                "metadata": result.metadata,
                "precursors": precursor_records,
                "paths": [
                    {
                        "product": structure(guess.product),
                        "transition_state": structure(guess.transition_state),
                        "metadata": guess.metadata,
                    }
                    for guess in result.guesses
                ],
            }
        )
        (run_dir / "result.json").write_text(json.dumps(native, indent=2, allow_nan=False) + "\n")
    except Exception as exc:
        (run_dir / "execution.log").write_text(traceback.format_exc())
        raise InvalidRequestError(
            f"Product-backward generation failed; see {run_dir / 'execution.log'}"
        ) from exc
    (run_dir / "execution.log").write_text(f"Generated {len(result.guesses)} product-derived TS guesses\n")
    transitions = tuple(
        TransitionStateConformer(
            guess.transition_state,
            {"path_index": index, **_json_value(guess.metadata or {})},
        )
        for index, guess in enumerate(result.guesses)
    )

    def pool(mols: list[Any]) -> Any:
        combined = Chem.Mol(mols[0])
        combined.RemoveAllConformers()
        for mol in mols:
            combined.AddConformer(Chem.Conformer(mol.GetConformer()), assignId=True)
        return combined

    metadata = {
        "builder_name": "4+2-product-stretch",
        "ts_sampling": "product-backward",
        "reactant_product_conformer_sampling": "independent-cached-precursors; product-derived-TS",
        "precursor_records": str(run_dir / "precursors.json"),
        "precursor_status": [sample.status for sample in precursors],
        "reactant_relative_pose": "not generated or used",
        "implementation": binding,
        "runtime": runtime,
        "parameters": config.parameters(),
        "resolved_parameters": resolved_parameters,
        "generation_metadata": _json_value(result.metadata),
        "paths": [dict(item.metadata) for item in transitions],
        "native_result": str(run_dir / "result.json"),
        "energy_semantics": "TS Energy properties are inherited product energies, not TS energies",
    }
    ts_set = TransitionStateConformerSet(transitions, metadata)
    reaction.transition_state_conformer_set = ts_set
    reactant_graph = Chem.Mol(reaction.merged_reactants)
    reactant_graph.RemoveAllConformers()
    return ReactionProfile(
        reaction,
        reactant_graph,
        pool([g.product for g in result.guesses]),
        ts_set,
        metadata,
    )
