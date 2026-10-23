"""Native, label-isolated inputs for the literature regression combinations."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BarrierRow:
    path_id: str
    ene_id: str
    diene_id: str
    rxn_smiles: str
    ene_smiles: str
    diene_smiles: str
    target: float | None = None

    @property
    def pair_id(self) -> str:
        # Unambiguous even when an upstream ID contains a separator.
        import json

        return json.dumps([self.ene_id, self.diene_id], separators=(",", ":"))


def read_rows(path: Path, substrates: Path, *, labeled: bool,
              allow_empty: bool = False) -> tuple[BarrierRow, ...]:
    """Require an explicit identity map; never infer ene/diene from SMILES order."""
    with substrates.open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    lookup: dict[tuple[str, str], str] = {}
    for entry in entries:
        key = (entry["role"], entry["substrate_id"])
        if key[0] not in {"ene", "diene"} or not key[1] or not entry["smiles"]:
            raise ValueError("Invalid substrate identity map")
        if key in lookup:
            raise ValueError(f"Duplicate substrate identity: {key}")
        lookup[key] = entry["smiles"]
    with path.open(newline="") as stream:
        native = list(csv.DictReader(stream))
    result = []
    for row in native:
        for field in ("path_id", "ene_id", "diene_id", "rxn_smiles"):
            if not row.get(field, "").strip():
                raise ValueError(f"Missing {field}")
        value = row.get("G_T_activate", "").strip()
        if not labeled and value:
            raise ValueError("Unrevealed candidate input must not contain G_T_activate labels")
        target = float(value) if labeled else None
        if target is not None and not math.isfinite(target):
            raise ValueError("Barrier labels must be finite")
        result.append(BarrierRow(
            row["path_id"], row["ene_id"], row["diene_id"], row["rxn_smiles"],
            lookup[("ene", row["ene_id"])], lookup[("diene", row["diene_id"])], target,
        ))
    if (not result and not allow_empty) or len({r.path_id for r in result}) != len(result):
        raise ValueError("Expected nonempty rows with unique path_id")
    return tuple(result)


def validate_partition(train: Sequence[BarrierRow], pool: Sequence[BarrierRow]) -> None:
    if {r.path_id for r in train} & {r.path_id for r in pool}:
        raise ValueError("Revealed and pool paths overlap")
    if {r.pair_id for r in train} & {r.pair_id for r in pool}:
        raise ValueError("Pair acquisition requires disjoint revealed/pool pairs")


def molecule(smiles: str) -> Any:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


def fingerprint(smiles: str, *, radius: int, size: int, hydrogens: bool = False,
                chirality: bool = False) -> Any:
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    mol = molecule(smiles)
    if hydrogens:
        mol = Chem.AddHs(mol)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=size, includeChirality=chirality,
    )
    return np.asarray(generator.GetFingerprintAsNumPy(mol), dtype=float)


def minot_features(rows: Sequence[BarrierRow]) -> Any:
    import numpy as np

    return np.asarray([
        np.concatenate([
            fingerprint(r.ene_smiles, radius=2, size=512, hydrogens=True),
            fingerprint(r.diene_smiles, radius=2, size=512, hydrogens=True),
        ]) for r in rows
    ])


def read_descriptors(path: Path) -> tuple[tuple[str, ...], dict[tuple[str, str], tuple[float, ...]]]:
    """Explicit pre-acquisition substrate descriptors; no missing-value imputation."""
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(name for name in reader.fieldnames or () if name.startswith("dft_"))
        if not columns or set(reader.fieldnames or ()) != {"role", "substrate_id", *columns}:
            raise ValueError("Descriptor CSV requires role, substrate_id and dft_* columns only")
        result = {}
        for row in reader:
            key = row["role"], row["substrate_id"]
            vector = tuple(float(row[name]) for name in columns)
            if key in result or key[0] not in {"ene", "diene"} or not all(map(math.isfinite, vector)):
                raise ValueError("Duplicate or invalid substrate descriptors")
            result[key] = vector
    return columns, result


def souza_features(rows: Sequence[BarrierRow],
                   descriptors: Mapping[tuple[str, str], tuple[float, ...]]) -> Any:
    import numpy as np

    result = []
    for row in rows:
        parts = row.rxn_smiles.split(">")
        if len(parts) != 3 or not parts[0] or not parts[2]:
            raise ValueError("Souza features require reactants>agents>products")
        difference = (
            fingerprint(parts[2], radius=4, size=2048, chirality=True)
            - fingerprint(parts[0], radius=4, size=2048, chirality=True)
        )
        result.append(np.concatenate([
            difference, descriptors[("ene", row.ene_id)], descriptors[("diene", row.diene_id)],
        ]))
    return np.asarray(result)


def structural_bits(smiles: str, radius: int) -> int:
    values = fingerprint(smiles, radius=radius, size=4096)
    return sum(1 << int(index) for index in values.nonzero()[0])
