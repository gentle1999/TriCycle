"""Verify the frozen DA campaign space and model asset binding."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import tomllib
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def require_hash(path: Path, expected: str) -> None:
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def count_csv(path: Path) -> int:
    with path.open(newline="") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def verify_manifest_files(root: Path, manifest: dict) -> None:
    for name, entry in manifest["files"].items():
        path = root / entry["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}: {path}")
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Size mismatch for {name}: {path}")
        require_hash(path, entry["sha256"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=Path("configs/da-v16-current-resources.toml"),
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    root = config_path.parent.parent
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    if config["schema"] != "tricycle.da-campaign-resources/v1":
        raise ValueError("Unsupported campaign resource schema")

    manifests = {}
    for kind in ("space", "model"):
        binding = config[kind]
        path = root / binding["manifest"]
        require_hash(path, binding["manifest_sha256"])
        manifest = json.loads(path.read_text())
        if manifest["status"] != "frozen":
            raise ValueError(f"{kind} manifest is not frozen")
        verify_manifest_files(root, manifest)
        manifests[kind] = manifest

    space = manifests["space"]
    model = manifests["model"]
    selected = {role: root / config["space"][f"{role}_table"] for role in ("ene", "diene")}
    for role, path in selected.items():
        if path != root / space["files"][f"selected_{role}"]["path"]:
            raise ValueError(f"{role} table differs from the space manifest")
        if count_csv(path) != space["role_counts"][role]:
            raise ValueError(f"{role} table count differs from the space manifest")
    for field, file_key, count_key in (
        ("selected_pairs", "pairs", "selected_pairs"),
        ("enumerated_routes", "routes", "enumerated_routes"),
    ):
        path = root / config["space"][field]
        if path != root / space["files"][file_key]["path"]:
            raise ValueError(f"{field} differs from the space manifest")
        if count_csv(path) != space[count_key]:
            raise ValueError(f"{field} count differs from the space manifest")

    selection = json.loads((root / space["files"]["selection_manifest"]["path"]).read_text())
    pairs = json.loads((root / space["files"]["pair_manifest"]["path"]).read_text())
    enumeration = json.loads((root / space["files"]["enumeration_manifest"]["path"]).read_text())
    for role in ("ene", "diene"):
        expected = space["files"][f"selected_{role}"]["sha256"]
        if selection["outputs"][role] != expected:
            raise ValueError(f"Selection output hash differs for {role}")
        if pairs["selected_table_sha256"][role] != expected:
            raise ValueError(f"Pair selection hash differs for {role}")
    if enumeration["pair_csv_sha256"] != space["files"]["pairs"]["sha256"]:
        raise ValueError("Enumeration is not bound to the frozen pair table")
    if pairs["covered_ene"] != space["role_counts"]["ene"]:
        raise ValueError("Selected pairs do not cover every ene")
    if pairs["covered_diene"] != space["role_counts"]["diene"]:
        raise ValueError("Selected pairs do not cover every diene")
    if enumeration["pairs"] != space["selected_pairs"]:
        raise ValueError("Enumerated pair count differs from the frozen space")
    if enumeration["routes"] != space["enumerated_routes"]:
        raise ValueError("Enumerated route count differs from the frozen space")

    coverage_path = root / config["space"]["accepted_substrate_coverage"]
    if coverage_path != root / space["files"]["accepted_substrate_coverage"]["path"]:
        raise ValueError("Accepted substrate coverage differs from the space manifest")
    with coverage_path.open(newline="") as stream:
        coverage_rows = list(csv.DictReader(stream))
    if len(coverage_rows) != sum(space["role_counts"].values()):
        raise ValueError("Accepted substrate coverage row count is incomplete")
    history_path = root / space["files"]["accepted_history"]["path"]
    with history_path.open(newline="") as stream:
        historical = {
            (row["role"], row["isomeric_smiles"]): row["evidence"] for row in csv.DictReader(stream)
        }
    expected_ids = {}
    for role, path in selected.items():
        with path.open(newline="") as stream:
            expected_ids[role] = {
                row["zinc_id"] or row["fixed_substrate_id"] for row in csv.DictReader(stream)
            }
    for role, identities in expected_ids.items():
        observed = [row["identity"] for row in coverage_rows if row["role"] == role]
        if len(observed) != space["qm_accepted_substrates"][role]:
            raise ValueError(f"Accepted {role} count differs from the space manifest")
        if len(observed) != len(set(observed)) or set(observed) != identities:
            raise ValueError(f"Accepted {role} identities differ from the frozen selection")
    snapshots_path = root / space["files"]["supplemental_orca_statuses"]["path"]
    with snapshots_path.open() as stream:
        snapshots = [json.loads(line) for line in stream]
    snapshot_keys = set()
    for record in snapshots:
        raw = base64.b64decode(record["raw_base64"], validate=True)
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("Supplemental ORCA status snapshot hash mismatch")
        if json.loads(raw)["outcome"] != "accepted":
            raise ValueError("Supplemental ORCA status is not accepted")
        snapshot_keys.add((record["role"], record["identity"], record["remote_path"]))
    coverage_snapshot_keys = {
        (row["role"], row["identity"], row["evidence_ref"])
        for row in coverage_rows
        if row["evidence_kind"] == "accepted_orca_snapshot"
    }
    if coverage_snapshot_keys != snapshot_keys or len(snapshots) != len(snapshot_keys):
        raise ValueError("Supplemental ORCA snapshots differ from the coverage ledger")
    for row in coverage_rows:
        if row["evidence_kind"] == "accepted_history":
            key = (row["role"], row["isomeric_smiles"])
            if historical.get(key) != row["evidence_ref"]:
                raise ValueError(f"Historical acceptance differs for {key}")
        elif row["evidence_kind"] != "accepted_orca_snapshot":
            raise ValueError("Unknown substrate acceptance evidence kind")

    for field, key in (("rits_checkpoint", "last.ckpt"), ("dpa_weights", "dpa_model")):
        entry = model["files"][key] if key != "dpa_model" else model[key]
        if root / config["model"][field] != root / entry["path"]:
            raise ValueError(f"{field} differs from the model manifest")
        if key == "dpa_model":
            require_hash(root / entry["path"], entry["sha256"])
    checkpoint = json.loads((root / model["files"]["final-checkpoint.json"]["path"]).read_text())
    if checkpoint["sha256"] != model["files"]["last.ckpt"]["sha256"]:
        raise ValueError("RitS checkpoint receipt differs from the frozen checkpoint")
    corpus_path = root / config["training_data"]["manifest"]
    require_hash(corpus_path, model["training_corpus_manifest_sha256"])
    corpus = json.loads(corpus_path.read_text())
    if corpus["training_rows"] != model["training_rows"]:
        raise ValueError("RitS training row count differs from the frozen corpus")
    for filename, expected in corpus["files_sha256"].items():
        require_hash(corpus_path.parent / filename, expected)
    validation = json.loads(
        (root / model["files"]["native-full-validation.json"]["path"]).read_text()
    )
    if validation["status"] != "passed" or validation["rows"] != model["training_rows"]:
        raise ValueError("Native RitS validation does not match the model manifest")
    inference = json.loads((root / model["files"]["finetuned-report.json"]["path"]).read_text())
    if inference["status"] != "passed":
        raise ValueError("RitS functional generation did not pass")

    print(
        f"Verified {space['role_counts']['ene']} ene, "
        f"{space['role_counts']['diene']} diene, "
        f"{space['selected_pairs']} pairs, "
        f"{space['enumerated_routes']} routes, "
        f"{model['training_rows']} RitS rows, and both model weights."
    )


if __name__ == "__main__":
    main()
