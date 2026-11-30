"""Independent single-molecule sampling with a process-safe, mapped-order-neutral cache.

Cache computation is isolated in a child process so native force-field failures
remain precursor diagnostics and cannot abort product-derived TS generation.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem

from .bindings import implementation_binding
from .embedding import DEFAULT_PARAMS, fallback_embed, record_embedding_attempts
from .force_fields import sort_conformers_by_energy
from .geometry import _conformer_force_field, _ensure_force_field_properties
from .sampling import _force_field_optimize_with_fallback
from .settings import ValidForceField
from .stereo import filter_conformers_by_target_isomer

if TYPE_CHECKING:
    from ..product_backward import ProductBackwardConfig


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _save(path: Path, value: Any) -> None:
    # One atomic envelope, including its checksum, prevents torn cache records.
    data = json.dumps(value, sort_keys=True, allow_nan=False)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _canonical_fragment(fragment: Chem.Mol) -> tuple[str, Chem.Mol, tuple[int, ...]]:
    work = Chem.Mol(fragment)
    work.RemoveAllConformers()
    for atom in work.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.SanitizeMol(work)
    if len(Chem.GetMolFrags(work)) != 1:
        raise ValueError("Precursor sampling requires one connected molecule")
    smiles = Chem.MolToSmiles(work, canonical=True, isomericSmiles=True, allHsExplicit=True)
    params: Any = Chem.SmilesParserParams()
    params.removeHs = False
    canonical = Chem.MolFromSmiles(smiles, params)
    if canonical is None or canonical.GetNumAtoms() != work.GetNumAtoms():
        raise ValueError("Canonical precursor changed atom identity")
    match = work.GetSubstructMatch(canonical, useChirality=True)
    if len(match) != work.GetNumAtoms():
        raise ValueError("Cannot restore precursor atom order and stereochemistry")
    return smiles, canonical, tuple(match)


def _binding(smiles: str, sampling: dict[str, Any], max_retries: int) -> dict[str, Any]:
    return {
        "schema": "tricycle.precursor-conformers/v1",
        "smiles": smiles,
        "sampling": sampling,
        "max_retries": max_retries,
        "implementation": implementation_binding(),
        "runtime": {name: importlib.metadata.version(name)
                    for name in ("rdkit", "numpy", "ase", "gfnff", "joblib", "scipy")},
    }


def sample_precursor_conformers(mol: Chem.Mol, *, force_field: ValidForceField,
                               target_confs: int, num_threads: int, max_steps: int,
                               fmax: float) -> Chem.Mol:
    """Retain the established sampling/optimization protocol on one molecule."""
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Cannot jointly optimize disconnected precursors")
    embedded = fallback_embed(mol, params=DEFAULT_PARAMS, target_confs=target_confs,
                              num_threads=num_threads)
    if embedded.GetNumConformers() == 0:
        raise ValueError("No precursor conformer survived embedding/stereochemistry checks")
    optimized = _force_field_optimize_with_fallback(
        embedded, preferred_force_field=force_field, num_threads=num_threads,
        max_steps=max_steps, fmax=fmax,
    )
    if optimized.GetNumConformers() == 0:
        optimized = embedded
    optimized = _ensure_force_field_properties(
        optimized, force_field=_conformer_force_field(optimized.GetConformer(0), force_field),
        converged=False,
    )
    optimized = filter_conformers_by_target_isomer(optimized, mol)
    result = sort_conformers_by_energy(optimized, inplace=False)
    if result is None or result.GetNumConformers() == 0:
        raise ValueError("No precursor conformer survived original stereochemistry checks")
    return result


@dataclass(frozen=True)
class PrecursorSample:
    molecule: Chem.Mol
    status: str
    cache_key: str | None
    cache_hit: bool
    cache_entry: str | None
    error: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "status": self.status, "cache_key": self.cache_key, "cache_hit": self.cache_hit,
            "cache_entry": self.cache_entry, "error": self.error,
            "atom_maps": [a.GetAtomMapNum() for a in self.molecule.GetAtoms()],
            "atomic_numbers": [a.GetAtomicNum() for a in self.molecule.GetAtoms()],
            "conformers": [{"positions": c.GetPositions().tolist(),
                            "properties": c.GetPropsAsDict()} for c in self.molecule.GetConformers()],
        }


def _decode(fragment: Chem.Mol, canonical: Chem.Mol, match: tuple[int, ...],
            payload: dict[str, Any]) -> Chem.Mol:
    mol = Chem.Mol(fragment)
    mol.RemoveAllConformers()
    for entry in payload.get("conformers", []):
        positions = np.asarray(entry["positions"], dtype=float)
        if positions.shape != (canonical.GetNumAtoms(), 3) or not np.isfinite(positions).all():
            raise ValueError("Invalid cached precursor coordinates")
        conf = Chem.Conformer(mol.GetNumAtoms())
        for src, dst in enumerate(match):
            conf.SetAtomPosition(dst, positions[src])
        properties = entry["properties"]
        energy = float(properties["Energy"])
        if not np.isfinite(energy):
            raise ValueError("Invalid cached precursor energy")
        conf.SetDoubleProp("Energy", energy)
        conf.SetProp("ForceField", str(properties["ForceField"]))
        conf.SetBoolProp("Converged", bool(properties["Converged"]))
        mol.AddConformer(conf, assignId=True)
    if payload["status"] == "succeeded":
        checked = filter_conformers_by_target_isomer(mol, fragment)
        if not mol.GetNumConformers() or checked.GetNumConformers() != mol.GetNumConformers():
            raise ValueError("Cached precursor stereochemistry changed")
    return mol


def cached_precursor(fragment: Chem.Mol, config: ProductBackwardConfig, cache_dir: Path,
                     *, max_retries: int = 2) -> PrecursorSample:
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be nonnegative")
    smiles, canonical, match = _canonical_fragment(fragment)
    binding = _binding(smiles, {key: getattr(config, key) for key in (
        "force_field", "target_confs", "num_threads", "max_steps", "fmax",
    )}, max_retries)
    key = _digest(binding)
    directory = cache_dir / key
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        # The OS releases the lock on crashes; no PID-file stale-lock heuristic.
        fcntl.flock(lock, fcntl.LOCK_EX)
        result_file = directory / "result.json"
        hit = result_file.exists()
        if hit:
            envelope = json.loads(result_file.read_text())
            payload = envelope["payload"]
            if envelope["sha256"] != _digest(payload) or payload["binding"] != binding:
                raise ValueError("Precursor cache checksum or scientific binding mismatch")
        else:
            _save(directory / "request.json", binding)
            payload = {"binding": binding, "status": "failed",
                       "error": "Precursor retry budget exhausted by interrupted attempts",
                       "conformers": []}
            for index in range(len(list(directory.glob("attempt-*"))), max_retries + 1):
                attempt = directory / f"attempt-{index:03d}"
                attempt.mkdir()
                with (attempt / "process.log").open("w") as log:
                    completed = subprocess.run(
                        [sys.executable, "-m", "tricycle_reactionopt.product_geometry.precursors",
                         str(directory / "request.json"), str(attempt)],
                        stdout=log, stderr=subprocess.STDOUT, check=False,
                    )
                _save(attempt / "process-exit.json", {"returncode": completed.returncode})
                outcome = attempt / "outcome.json"
                if completed.returncode == 0 and outcome.exists():
                    payload = json.loads(outcome.read_text())
                else:
                    payload = {"binding": binding, "status": "failed", "conformers": [],
                               "error": f"Precursor child exited with code {completed.returncode}"}
                if payload["status"] == "succeeded":
                    break
            payload["attempt_count"] = len(list(directory.glob("attempt-*")))
            # Validate before publishing. A damaged entry is never silently reused.
            _decode(fragment, canonical, match, payload)
            _save(result_file, {"payload": payload, "sha256": _digest(payload)})
        mol = _decode(fragment, canonical, match, payload)
    return PrecursorSample(mol, payload["status"], key, hit, str(result_file), payload.get("error"))


def sample_precursors(mol: Chem.Mol, config: ProductBackwardConfig, cache_dir: Path,
                      *, max_retries: int = 2) -> tuple[PrecursorSample, ...]:
    samples = []
    for fragment in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True):
        try:
            sample = cached_precursor(fragment, config, cache_dir, max_retries=max_retries)
        except Exception as exc:
            empty = Chem.Mol(fragment)
            empty.RemoveAllConformers()
            sample = PrecursorSample(empty, "failed", None, False, None,
                                     f"{type(exc).__name__}: {exc}")
        samples.append(sample)
    return tuple(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("attempt", type=Path)
    args = parser.parse_args()
    binding = json.loads(args.request.read_text())
    expected = _binding(binding["smiles"], binding["sampling"],
                        binding["max_retries"])
    if expected != binding:
        raise ValueError("Precursor child scientific binding differs from the request")
    # Import and calculate only in this disposable child, with identical settings.
    params: Any = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(binding["smiles"], params)
    payload: dict[str, Any] = {"binding": binding, "status": "failed", "conformers": []}
    with record_embedding_attempts() as records:
        try:
            result = sample_precursor_conformers(mol, **binding["sampling"])
            payload.update(status="succeeded", conformers=[
                {"positions": conf.GetPositions().tolist(), "properties": {
                    "Energy": conf.GetDoubleProp("Energy"),
                    "ForceField": conf.GetProp("ForceField"),
                    "Converged": conf.GetBoolProp("Converged"),
                }} for conf in result.GetConformers()
            ])
        except Exception as exc:
            payload["error"] = f"{type(exc).__name__}: {exc}"
            (args.attempt / "failure.log").write_text(traceback.format_exc())
        finally:
            _save(args.attempt / "embedding.json", records)
    _save(args.attempt / "outcome.json", payload)


if __name__ == "__main__":
    main()
