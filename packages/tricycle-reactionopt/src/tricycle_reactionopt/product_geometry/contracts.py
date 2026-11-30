"""Product/TS geometry contracts and strict structure validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem

from ..reaction_profile import ReactionPathContext as ReactionPathContext


@dataclass(frozen=True)
class ProductConformer:
    product: Chem.Mol
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ProductConformerSet:
    guesses: tuple[ProductConformer, ...]
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ProductTransitionStateGuess:
    transition_state: Chem.Mol
    product: Chem.Mol
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ProductTransitionStateGuessSet:
    guesses: tuple[ProductTransitionStateGuess, ...]
    metadata: Mapping[str, Any] | None = None


def builder_metadata(
    *,
    builder_name: str,
    builder_type: str,
    parameters: Mapping[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "builder_name": builder_name,
        "builder_type": builder_type,
        "parameters": dict(parameters or {}),
        **extra,
    }


def validate_structure(mol: Any, reference: Any, *, topology: bool) -> None:
    if mol is None or mol.GetNumConformers() != 1:
        raise ValueError("Path structure must contain exactly one conformer")

    def identity(m: Any) -> list[tuple[int, int]]:
        return [(a.GetAtomMapNum(), a.GetAtomicNum()) for a in m.GetAtoms()]

    if identity(mol) != identity(reference):
        raise ValueError("Path structure must preserve complete atom identity and order")
    conf = mol.GetConformer()
    if not np.isfinite(conf.GetPositions()).all():
        raise ValueError("Path structure has nonfinite coordinates")
    if not all(conf.HasProp(key) for key in ("ForceField", "Energy", "Converged")):
        raise ValueError(
            "Path structure must retain force field, energy and convergence properties"
        )
    if topology and not np.array_equal(
        Chem.GetAdjacencyMatrix(mol, useBO=True), Chem.GetAdjacencyMatrix(reference, useBO=True)
    ):
        raise ValueError("Path endpoint topology differs from the reaction")
