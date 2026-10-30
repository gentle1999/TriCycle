# Static interfaces preserve the hash-bound runtime implementation.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .screening_rules import ScreeningRules

CLASS_VERSION: str = ...
ENE_RINGS: tuple[str, ...] = ...
DIENE_RINGS: tuple[str, ...] = ...
LOCAL_SMARTS: dict[str, tuple[str, str]] = ...
FAMILY_SMARTS: dict[str, str] = ...

def _profiles(role: str) -> list[tuple[str, tuple[int, ...]]]: ...
def class_id(role: str, center: str, substitution: tuple[int, ...], ring: str) -> str: ...
def class_catalog() -> list[dict[str, Any]]: ...
def _distance(
    mol: Any,
    start: int,
    stop: int,
    *,
    forbidden: set[int],
    excluded_edge: frozenset[int] = frozenset(),
) -> int | None: ...

@dataclass(frozen=True)
class SubstrateClass:
    class_id: str
    center_type: str
    substitution_counts: tuple[int, ...]
    substitution_total: int
    extra_substitution_counts: tuple[int, ...]
    extra_substitution_total: int
    ring_topology: str
    oriented_ring_bonds: str
    core_atoms: tuple[int, ...]
    equivalent_raw_sites: int
    aromatic_core: bool
    cumulated_core: bool
    reactive_bond_min_ring_sizes: tuple[int | None, ...]
    common_diene_ring_size: int | None
    site_ring_system_elements: tuple[str, ...]
    ring_system_tags: tuple[str, ...]
    remote_ring_extra_connections: int
    local_functional_tags: tuple[str, ...]
    chemical_family_tags: tuple[str, ...]
    site_bond_stereo: tuple[str, ...]
    specified_atom_stereo: tuple[tuple[int, str], ...]

    def to_dict(self) -> dict[str, Any]: ...

class SubstrateClassifier:
    def __init__(self, rules: ScreeningRules | None = None) -> None: ...
    def _primary(self, mol: Any, path: tuple[int, ...], role: str) -> tuple: ...
    def classify(self, smiles: str, role: str) -> SubstrateClass: ...
