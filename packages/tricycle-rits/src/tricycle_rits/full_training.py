"""Full-data native RitS preparation and generation checks in the selected image.

Torch, PyG and RDKit are supplied by the explicitly selected RitS runtime. This
module uses the native inference encoder for training conditions, without
installing dependencies or splitting data. TS geometry supplies targets only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import tempfile
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _molecules(reaction: str) -> tuple[Any, Any]:
    from rdkit import Chem

    parts = reaction.split(">>")
    if len(parts) != 2:
        raise ValueError("Expected one mapped reactant>>product pair")
    params: Any = Chem.SmilesParserParams()
    params.removeHs = False
    molecules = tuple(Chem.MolFromSmiles(part, params) for part in parts)
    if any(mol is None for mol in molecules):
        raise ValueError("RDKit could not parse the mapped reaction")
    signatures = []
    for mol in molecules:
        atoms = sorted(mol.GetAtoms(), key=lambda atom: atom.GetAtomMapNum())
        if [a.GetAtomMapNum() for a in atoms] != list(range(1, len(atoms) + 1)):
            raise ValueError("Atom maps must be the complete unique 1..N sequence")
        if any(a.GetTotalNumHs() for a in atoms):
            raise ValueError("Hydrogens must be explicit mapped atoms")
        signatures.append([a.GetSymbol() for a in atoms])
    if signatures[0] != signatures[1]:
        raise ValueError("Mapped reactant/product elements differ")
    return molecules  # type: ignore[return-value]


def _xyz_elements(xyz: str) -> list[str]:
    lines = xyz.strip().splitlines()
    if len(lines) < 3 or int(lines[0]) < 1 or len(lines) != int(lines[0]) + 2:
        raise ValueError("Invalid XYZ atom count")
    symbols = []
    for line in lines[2:]:
        fields = line.split()
        if len(fields) != 4 or not all(math.isfinite(float(x)) for x in fields[1:]):
            raise ValueError("Malformed or non-finite XYZ coordinate")
        symbols.append(fields[0])
    return symbols


def _check_native_bonds(
    data: Any, molecules: tuple[Any, Any], *, kekulize: bool = False, add_stereo: bool = False
) -> None:
    """Compare actual native tensors against bonds keyed directly by atom maps."""
    expected: dict[tuple[int, int], list[int]] = {}
    for side, mol in enumerate(molecules):
        if kekulize:
            from rdkit import Chem

            mol = Chem.Mol(mol)
            Chem.Kekulize(mol, clearAromaticFlags=True)
        for bond in mol.GetBonds():
            a = bond.GetBeginAtom().GetAtomMapNum() - 1
            b = bond.GetEndAtom().GetAtomMapNum() - 1
            value = 4 if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble())
            if value not in {1, 2, 3, 4}:
                raise ValueError("Unsupported native bond type")
            for edge in ((a, b), (b, a)):
                expected.setdefault(edge, [0, 0])[side] = value
    observed = {
        tuple(edge): values
        for edge, values in zip(data.edge_index.T.tolist(), data.edge_attr.tolist(), strict=True)
    }
    allowed = set(range(9 if add_stereo else 5))
    if any(len(values) != 2 or not any(values) or any(v not in allowed for v in values)
           for values in observed.values()):
        raise ValueError("Invalid native chemical/stereo edge encoding")
    chemical = {
        edge: [v if v <= 4 else 0 for v in values]
        for edge, values in observed.items() if any(0 < v <= 4 for v in values)
    }
    if len(observed) != data.edge_index.shape[1] or chemical != expected:
        raise ValueError("Native bond tensors disagree with mapped reactant/product bonds")


def _prepare_sample(
    native: Any, inference: Any, reaction: str, xyz: str, charge: int,
    molecules: tuple[Any, Any],
) -> Any:
    """Use mapped inference conditions and preserve native geometry targets.

    Native training stereo reconstruction loses bond orders and infers labels
    from the TS target. Reuse the selected source's inference encoder instead;
    unspecified SMILES stereochemistry must remain unspecified in training.
    """
    import torch

    targets = native.process_reaction(
        *reaction.split(">>"), xyz, kekulize=True, add_stereo=False,
    )
    _check_native_bonds(targets, molecules, kekulize=True)
    data = inference.process_reaction_smarts(
        *reaction.split(">>"), charge=charge, kekulize=True, add_stereo=True,
    )
    _check_native_bonds(data, molecules, kekulize=True, add_stereo=True)
    if not torch.equal(data.numbers, targets.numbers):
        raise ValueError("Training and inference atom order differs")
    if not torch.equal(data.charges, torch.full_like(data.numbers, charge, dtype=torch.int8)):
        raise ValueError("Inference system-charge encoding differs from the training request")
    for field in ("ts_coord", "r_coord", "p_coord"):
        coordinates = getattr(targets, field)
        if coordinates.shape != (len(data.numbers), 3) or not torch.isfinite(coordinates).all():
            raise ValueError(f"Native {field} coordinates are malformed or non-finite")
        setattr(data, field, coordinates.clone())
    return data


def prepare_full_training(*, export: Path, source: Path, output: Path) -> dict[str, Any]:
    """Keep all DPA targets with inference-identical mapped graph conditions."""
    import torch
    from torch_geometric.data import Data

    native_path = source / "data_processing/prepare_dpa_ts_for_training.py"
    spec = importlib.util.spec_from_file_location("rits_native_preprocessing", native_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load native preprocessing: {native_path}")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    common_path = source / "data_processing/prepare_ts1x_for_training.py"
    if Path(native.process_reaction.__code__.co_filename).resolve() != common_path.resolve():
        raise ValueError("DPA preprocessing imported a different RitS source tree")
    inference_path = source / "scripts/sample_transition_state.py"
    inference_spec = importlib.util.spec_from_file_location("rits_native_inference", inference_path)
    if inference_spec is None or inference_spec.loader is None:
        raise ValueError(f"Cannot load native inference encoding: {inference_path}")
    inference = importlib.util.module_from_spec(inference_spec)
    inference_spec.loader.exec_module(inference)
    if Path(inference.process_reaction_smarts.__code__.co_filename).resolve() != inference_path.resolve():
        raise ValueError("Inference encoding imported a different RitS source tree")
    output.mkdir(parents=True, exist_ok=False)
    processed = output / "processed"
    processed.mkdir()
    samples: list[Any] = []
    rejected: list[dict[str, Any]] = []
    reactions: dict[str, None] = {}
    row_count = 0
    charged_rows = 0
    isotope_rows = 0
    charge_counts: dict[int, int] = {}
    edge_label_counts = torch.zeros(9, dtype=torch.long)
    with tempfile.TemporaryDirectory() as scratch, export.open(newline="", encoding="utf-8") as handle:
        xyz_path = Path(scratch) / "geometry.xyz"
        for index, row in enumerate(csv.DictReader(handle)):
            row_count += 1
            reaction, xyz = row["mapped_reaction_smiles"], row["ts_structure"]
            try:
                molecules = _molecules(reaction)
                charged_rows += any(a.GetFormalCharge() for mol in molecules for a in mol.GetAtoms())
                isotope_rows += any(a.GetIsotope() for mol in molecules for a in mol.GetAtoms())
                elements = [a.GetSymbol() for a in sorted(
                    molecules[0].GetAtoms(), key=lambda atom: atom.GetAtomMapNum()
                )]
                if _xyz_elements(xyz) != elements:
                    raise ValueError("XYZ elements disagree with ascending atom maps")
                xyz_path.write_text(xyz)
                block, symbols, _coords, charge = native._parse_xyz(xyz_path)
                expected_numbers = native._mapped_atomic_numbers(reaction)
                if [native.ATOMIC_NUMBERS[s] for s in symbols] != expected_numbers:
                    raise ValueError("Native DPA atom-order validation failed")
                net_charges = [sum(a.GetFormalCharge() for a in mol.GetAtoms()) for mol in molecules]
                if net_charges != [charge, charge]:
                    raise ValueError("XYZ system charge disagrees with mapped reactant/product charge")
                data = _prepare_sample(native, inference, reaction, block, charge, molecules)
                data.id = f"gt-{index:06d}"
                samples.append(data)
                edge_label_counts += torch.bincount(data.edge_attr.flatten().long(), minlength=9)
                charge_counts[charge] = charge_counts.get(charge, 0) + 1
                reactions[reaction] = None
            except Exception as error:
                rejected.append({"source_row": index, "reaction": reaction,
                                 "error": f"{type(error).__name__}: {error}"})
            if row_count % 1000 == 0:
                print(f"Validated {row_count} source geometries; rejected={len(rejected)}", flush=True)
    manifest = {
        "schema": "tricycle.rits-full-training/v3", "export_sha256": _sha256(export),
        "native_preprocessing_sha256": _sha256(native_path), "source_geometries": row_count,
        "native_common_preprocessing_sha256": _sha256(common_path),
        "native_inference_encoder_sha256": _sha256(inference_path),
        "preparation_worker_sha256": _sha256(Path(__file__)),
        "conditioning": "native process_reaction_smarts; mapped SMILES stereo, never TS-derived",
        "edge_label_counts": edge_label_counts.tolist(),
        "unique_mapped_reactions": len(reactions), "train_samples": len(samples),
        "validation_samples": 0, "test_samples": 0, "rejections": rejected,
        "reverse_augmentation": False, "kekulize": True, "add_stereo": True,
        "native_charge_encoding": "XYZ system charge repeated per atom, as in native DPA preparation",
        "system_charge_counts": charge_counts,
        "native_isotope_encoding": "atomic number only, as in the selected native preprocessor",
        "rows_with_formal_charges": charged_rows, "rows_with_isotopes": isotope_rows,
        "selection": "all exported geometries; no geometry or reaction deduplication",
        "inference_test_scope": "functionality only; training inputs, no heldout evaluation",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if rejected or not samples:
        raise ValueError(f"Preparation failed: {len(rejected)} incompatible rows; no training files published")
    native._save_dataset(samples, processed / "train_h.pt")
    # A one-boundary slice has zero graphs. No real sample is reused as a heldout.
    empty = (Data(numbers=torch.empty(0, dtype=torch.uint8)),
             {"numbers": torch.tensor([0], dtype=torch.long)})
    for split in ("val", "test"):
        torch.save(empty, processed / f"{split}_h.pt")
    # The selected native RitS source supplies this module inside the worker.
    from megalodon.data.molecule_dataset import MoleculeDataset  # type: ignore[import-not-found]

    lengths = {
        split: len(MoleculeDataset(str(output), "processed", split))
        for split in ("train", "val", "test")
    }
    if lengths != {"train": len(samples), "val": 0, "test": 0}:
        raise ValueError(f"Native dataset loader returned unexpected lengths: {lengths}")
    manifest["native_loader_lengths"] = lengths
    # Spread functional inputs over deterministic sorted reaction identities.
    keys = sorted(reactions)
    count = min(16, len(keys))
    selected = [keys[i * (len(keys) - 1) // max(1, count - 1)] for i in range(count)]
    (output / "functional-reactions.smi").write_text("\n".join(selected) + "\n")
    manifest["files_sha256"] = {p.name: _sha256(p) for p in processed.iterdir()}
    manifest["functional_reactions"] = count
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_inference(*, reactions: Path, xyz: Path, report: Path) -> dict[str, Any]:
    inputs = reactions.read_text().splitlines()
    lines = xyz.read_text().splitlines()
    blocks = []
    offset = 0
    while offset < len(lines):
        if not lines[offset].strip():
            offset += 1
            continue
        size = int(lines[offset])
        blocks.append("\n".join(lines[offset:offset + size + 2]))
        offset += size + 2
    if len(inputs) != len(blocks):
        raise ValueError(f"Expected {len(inputs)} generated structures, found {len(blocks)}")
    for reaction, block in zip(inputs, blocks, strict=True):
        mol, _ = _molecules(reaction)
        expected = [a.GetSymbol() for a in sorted(mol.GetAtoms(), key=lambda a: a.GetAtomMapNum())]
        if _xyz_elements(block) != expected:
            raise ValueError("Generated XYZ elements or order differ from the mapped input")
    result = {"status": "passed", "structures": len(blocks), "xyz_sha256": _sha256(xyz),
              "checks": ["complete output count", "mapped element order", "finite coordinates"],
              "scope": "functional generation check on training reactions; not generalization or TS validation"}
    report.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    prepare = commands.add_parser("prepare")
    for name in ("export", "source", "output"):
        prepare.add_argument(f"--{name}", type=Path, required=True)
    verify = commands.add_parser("verify-inference")
    for name in ("reactions", "xyz", "report"):
        verify.add_argument(f"--{name}", type=Path, required=True)
    args = vars(parser.parse_args())
    operation = args.pop("operation")
    result = prepare_full_training(**args) if operation == "prepare" else verify_inference(**args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
