"""Replace one failed substrate without reducing its class diversity floor."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
import tomllib
from pathlib import Path
from typing import Any

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from .conformers import sample_conformer_ensemble
from .models import ConformerSamplingConfig
from .success_preserving_selection import _floor


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replace(request: dict[str, Any]) -> dict[str, Any]:
    """Bind an observed embedding failure to one screened, embeddable swap."""
    required = {"source_selection_dir", "failed_sampling_json", "output_dir", "role",
                "failed_zinc_id", "replacement_zinc_id"}
    if set(request) != required or request["role"] not in {"ene", "diene"}:
        raise ValueError("invalid embedding replacement request")
    source = Path(request["source_selection_dir"]).resolve(strict=True)
    failure = Path(request["failed_sampling_json"]).resolve(strict=True)
    output = Path(request["output_dir"])
    if output.exists():
        raise FileExistsError("replacement output must be a new directory")
    manifest_path = source / "selection.json"
    prior = json.loads(manifest_path.read_text())
    if prior.get("schema_version") != "success-preserving-selection-v1" or prior.get("status") != "succeeded":
        raise ValueError("source must be an accepted success-preserving selection")
    baseline_path = Path(prior["request"]["baseline_dir"]) / "selection.json"
    if _sha(baseline_path) != prior["baseline_sha256"]:
        raise ValueError("source baseline binding changed")
    baseline = json.loads(baseline_path.read_text())
    fingerprint = baseline["fingerprint"]
    bits = int(fingerprint["bits"])
    if bits < 1 or int(fingerprint["radius"]) != 3:
        raise ValueError("unsupported selection fingerprint")
    tables = {role: _read(source / f"selected-{role}.csv") for role in ("ene", "diene")}
    for role, rows in tables.items():
        if (len(rows) != 1000 or _sha(source / f"selected-{role}.csv") !=
                prior["roles"][role]["selected_sha256"]):
            raise ValueError(f"source {role} selection changed")
    role = request["role"]
    matches = [(index, row) for index, row in enumerate(tables[role])
               if row["zinc_id"] == str(request["failed_zinc_id"])]
    if len(matches) != 1:
        raise ValueError("failed substrate is not unique in the selected role")
    index, outgoing = matches[0]
    if outgoing["selection_mode"] == "fixed":
        raise ValueError("fixed substrate cannot be replaced")
    failure_record = json.loads(failure.read_text())
    if (failure_record.get("complete") is not False or
            not str(failure_record.get("identity", "")).endswith("-" + outgoing["zinc_id"]) or
            "stereochemistry" not in str(failure_record.get("error", ""))):
        raise ValueError("observed stereochemistry embedding failure is missing")
    database = Path(prior["request"]["candidate_dir"]) / "classified-substrates.sqlite"
    expected_db = prior["candidate_bindings"].get(str(database))
    if expected_db is None or _sha(database) != expected_db:
        raise ValueError("classified candidate pool changed")
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        record = connection.execute("SELECT * FROM molecules WHERE role=? AND zinc_id=?",
                                    (role, str(request["replacement_zinc_id"]))).fetchone()
    finally:
        connection.close()
    if record is None or record["class_id"] != outgoing["class_id"]:
        raise ValueError("replacement is absent from the same screened class")
    candidate = dict(record)
    if candidate["isomeric_smiles"] in {row["isomeric_smiles"] for row in tables[role]}:
        raise ValueError("replacement is already selected")
    molecule = Chem.MolFromSmiles(candidate["isomeric_smiles"])
    if molecule is None:
        raise ValueError("replacement stereochemical SMILES cannot be parsed")
    conformers = sample_conformer_ensemble(molecule, ConformerSamplingConfig(), side=role)
    if conformers.GetNumConformers() < 1:
        raise ValueError("replacement did not produce a stereochemistry-preserving conformer")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(fingerprint["radius"]), fpSize=bits,
        includeChirality=bool(fingerprint["includeChirality"]),
    )
    class_rows = [row for row in tables[role] if row["class_id"] == outgoing["class_id"]]
    floor_before = _floor(class_rows, bits)
    replacement = dict(outgoing)
    for key in ("zinc_id", "isomeric_smiles", "connectivity_smiles", "canonical_smiles",
                "source_file", "source_line", "source_rows", "class_id", "heavy_atom_count"):
        replacement[key] = str(candidate[key])
    replacement["ecfp6_on_bits"] = json.dumps(
        list(generator.GetFingerprint(molecule).GetOnBits()), separators=(",", ":"),
    )
    replacement["selection_mode"] = "embedding_replacement"
    tables[role][index] = replacement
    updated_class = [row for row in tables[role] if row["class_id"] == outgoing["class_id"]]
    floor_after = _floor(updated_class, bits)
    if floor_after + 1e-12 < floor_before:
        raise ValueError("replacement reduces the class minimum fingerprint distance")
    prior_fps: list[DataStructs.ExplicitBitVect] = []
    for row in sorted((row for row in updated_class if row["selection_mode"] != "fixed"),
                      key=lambda row: int(row["pick_rank"])):
        fp = DataStructs.ExplicitBitVect(bits)
        for bit in json.loads(row["ecfp6_on_bits"]):
            fp.SetBit(int(bit))
        row["minimum_distance_to_earlier_picks"] = (
            "" if not prior_fps else str(1.0 - max(DataStructs.BulkTanimotoSimilarity(fp, prior_fps)))
        )
        prior_fps.append(fp)
    output.mkdir(parents=True)
    try:
        unchanged = "diene" if role == "ene" else "ene"
        shutil.copy2(source / f"selected-{unchanged}.csv", output / f"selected-{unchanged}.csv")
        _write(output / f"selected-{role}.csv", tables[role])
        result = {
            "schema_version": "tricycle.embedding-replacement/v1", "status": "succeeded",
            "source_selection_dir": str(source),
            "source_selection_manifest_sha256": _sha(manifest_path),
            "classification_db_sha256": expected_db,
            "failed_sampling_json": str(failure), "failed_sampling_sha256": _sha(failure),
            "role": role, "failed_zinc_id": outgoing["zinc_id"],
            "replacement_zinc_id": replacement["zinc_id"],
            "failed_smiles": outgoing["isomeric_smiles"],
            "replacement_smiles": replacement["isomeric_smiles"],
            "class_id": outgoing["class_id"], "class_minimum_distance_before": floor_before,
            "class_minimum_distance_after": floor_after,
            "replacement_conformers": conformers.GetNumConformers(),
            "fingerprint": fingerprint, "rdkit_version": rdBase.rdkitVersion,
            "selected_counts": {key: len(rows) for key, rows in tables.items()},
            "outputs": {key: _sha(output / f"selected-{key}.csv") for key in ("ene", "diene")},
        }
        (output / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    except BaseException:
        shutil.rmtree(output)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    result = replace(tomllib.loads(args.request.read_text()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
