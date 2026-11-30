import csv
import hashlib
import json

from tricycle_sampling.dpa_route_reuse import reconcile_routes


def _write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exact_product_reuse_preserves_other_route_as_pending(tmp_path):
    pairs = tmp_path / "pairs"
    enumeration = tmp_path / "enumeration"
    pairs.mkdir()
    enumeration.mkdir()
    _write_csv(pairs / "pairs.csv", [{"pair_id": "p1", "ene_id": "e1", "diene_id": "d1",
                                      "ene_index": 0, "diene_index": 0,
                                      "ene_smiles": "C=C", "diene_smiles": "C=CC=C"}])
    _write_csv(pairs / "historical-routes.csv", [
        {"ene_index": 0, "diene_index": 0, "product_smiles": "C1=CCCCC1",
         "source_row": 7, "mapped_reaction_sha256": "a" * 64},
    ])
    (pairs / "manifest.json").write_text(json.dumps({
        "status": "succeeded", "selected_pairs": 1,
        "historical_reuse": {"selected_accepted_routes": 1},
        "files": {name: _sha(pairs / name) for name in
                  ("pairs.csv", "historical-routes.csv")},
    }))
    routes = [
        {"reaction_index": 0, "reaction_id": "r1", "pair_id": "p1",
         "ene_id": "e1", "diene_id": "d1", "ene_smiles": "C=C",
         "diene_smiles": "C=CC=C", "product_smiles": "C1=CCCCC1"},
        {"reaction_index": 1, "reaction_id": "r2", "pair_id": "p1",
         "ene_id": "e1", "diene_id": "d1", "ene_smiles": "C=C",
         "diene_smiles": "C=CC=C", "product_smiles": "C1=CCCC(C)C1"},
    ]
    _write_csv(enumeration / "routes.csv", routes)
    (enumeration / "manifest.json").write_text(json.dumps({
        "status": "succeeded", "routes": 2,
        "pair_csv_sha256": _sha(pairs / "pairs.csv"),
        "files": {"routes.csv": _sha(enumeration / "routes.csv")},
    }))
    result = reconcile_routes(pairs, enumeration, tmp_path / "reconciled")
    assert result["total_optimization_routes"] == 2
    assert result["accepted_prior_optimization_routes"] == 1
    assert result["pending_optimization_routes"] == 1
    with (tmp_path / "reconciled/pending-routes.csv").open() as stream:
        pending = list(csv.DictReader(stream))
    assert len(pending) == 1
    assert pending[0]["reaction_index"] == "0"
    assert pending[0]["reaction_id"] == "r2"


def test_verified_geometry_requires_exact_mapped_reaction(tmp_path):
    pairs = tmp_path / "pairs"
    enumeration = tmp_path / "enumeration"
    prior = tmp_path / "prior-enumeration"
    geometry_dir = tmp_path / "geometry"
    for path in (pairs, enumeration, prior, geometry_dir):
        path.mkdir()
    pair = {"pair_id": "p1", "ene_id": "e1", "diene_id": "d1",
            "ene_index": 0, "diene_index": 0,
            "ene_smiles": "C=C", "diene_smiles": "C=CC=C"}
    _write_csv(pairs / "pairs.csv", [pair])
    (pairs / "manifest.json").write_text(json.dumps({
        "status": "succeeded", "selected_pairs": 1, "historical_reuse": None,
        "files": {"pairs.csv": _sha(pairs / "pairs.csv")}}))
    reaction = {"reaction_index": 0, "reaction_id": "r1", **pair,
                "product_smiles": "C1=CCCCC1", "mapped_reaction_smiles": "mapped-exact"}
    _write_csv(enumeration / "routes.csv", [reaction])
    _write_csv(prior / "routes.csv", [reaction])
    for directory in (enumeration, prior):
        (directory / "manifest.json").write_text(json.dumps({
            "status": "succeeded", "routes": 1,
            "pair_csv_sha256": _sha(pairs / "pairs.csv"),
            "files": {"routes.csv": _sha(directory / "routes.csv")}}))
    geometry = geometry_dir / "geometry-handoff-final.csv"
    _write_csv(geometry, [{"pending_index": 0, "reaction_id": "r1", "pair_id": "p1",
                           "shard": "shard-0", "local_index": 0, "xyz": "r1_ts.xyz",
                           "xyz_sha256": "a" * 64}])
    (geometry_dir / "geometry-handoff-final.json").write_text(json.dumps({"verified_xyz": 1}))
    report = reconcile_routes(pairs, enumeration, tmp_path / "matched", geometry, prior)
    assert report["reused_verified_geometry_routes"] == 1
    assert report["pending_optimization_routes"] == 0
    assert len(list(csv.DictReader((tmp_path / "matched/reused-geometry.csv").open()))) == 1
    reaction["mapped_reaction_smiles"] = "changed-mapping"
    _write_csv(enumeration / "changed.csv", [reaction])
    (enumeration / "changed.csv").replace(enumeration / "routes.csv")
    manifest = json.loads((enumeration / "manifest.json").read_text())
    manifest["files"]["routes.csv"] = _sha(enumeration / "routes.csv")
    (enumeration / "manifest.json").write_text(json.dumps(manifest))
    report = reconcile_routes(pairs, enumeration, tmp_path / "mismatched", geometry, prior)
    assert report["reused_verified_geometry_routes"] == 0
    assert report["pending_optimization_routes"] == 1
    assert report["prior_geometry_identity_mismatches"] == ["r1"]
