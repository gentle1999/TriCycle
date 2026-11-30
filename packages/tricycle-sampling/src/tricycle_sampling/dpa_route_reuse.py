"""Match fully enumerated Diels–Alder routes to accepted prior DPA optimizations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .initial_pairs import _canonical_unmapped


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def reconcile_routes(pair_selection: Path, enumeration: Path, output: Path,
                     prior_geometry_csv: Path | None = None,
                     prior_enumeration: Path | None = None) -> dict[str, Any]:
    """Keep one route task per native candidate and omit only exact accepted paths."""
    if (prior_geometry_csv is None) != (prior_enumeration is None):
        raise ValueError("prior geometry and its enumeration must be supplied together")
    selection_manifest = json.loads((pair_selection / "manifest.json").read_text())
    enumeration_manifest = json.loads((enumeration / "manifest.json").read_text())
    if selection_manifest["status"] != "succeeded" or enumeration_manifest["status"] != "succeeded":
        raise ValueError("pair selection and enumeration must be complete")
    for name, digest in selection_manifest["files"].items():
        if _sha(pair_selection / name) != digest:
            raise ValueError(f"pair selection {name} hash mismatch")
    for name, digest in enumeration_manifest["files"].items():
        if _sha(enumeration / name) != digest:
            raise ValueError(f"enumeration {name} hash mismatch")
    if _sha(pair_selection / "pairs.csv") != enumeration_manifest["pair_csv_sha256"]:
        raise ValueError("enumeration pair ledger differs from selection")
    pairs = {row["pair_id"]: row for row in _rows(pair_selection / "pairs.csv")}
    if len(pairs) != selection_manifest["selected_pairs"]:
        raise ValueError("pair ledger identity/count mismatch")
    history: dict[tuple[int, int, str], dict[str, str]] = {}
    if selection_manifest["historical_reuse"] is not None:
        for row in _rows(pair_selection / "historical-routes.csv"):
            key = (int(row["ene_index"]), int(row["diene_index"]), row["product_smiles"])
            if key in history:
                raise ValueError("duplicate prior route identity")
            history[key] = row
    routes = _rows(enumeration / "routes.csv")
    if len(routes) != enumeration_manifest["routes"]:
        raise ValueError("enumerated route count mismatch")
    if not routes:
        raise ValueError("no reaction routes were enumerated")
    prior_geometry: dict[str, dict[str, str]] = {}
    prior_routes: dict[str, dict[str, str]] = {}
    prior_source: dict[str, Any] | None = None
    if prior_geometry_csv is not None and prior_enumeration is not None:
        prior_manifest = json.loads((prior_enumeration / "manifest.json").read_text())
        if prior_manifest["status"] != "succeeded" or (
                _sha(prior_enumeration / "routes.csv") != prior_manifest["files"]["routes.csv"]):
            raise ValueError("prior enumeration is incomplete or changed")
        old_routes = _rows(prior_enumeration / "routes.csv")
        if len(old_routes) != prior_manifest["routes"]:
            raise ValueError("prior enumeration route count differs")
        prior_routes = {row["reaction_id"]: row for row in old_routes}
        if len(prior_routes) != len(old_routes):
            raise ValueError("prior enumeration contains duplicate route identities")
        geometry_report_path = prior_geometry_csv.with_suffix(".json")
        geometry_report = json.loads(geometry_report_path.read_text())
        geometry_rows = _rows(prior_geometry_csv)
        prior_geometry = {row["reaction_id"]: row for row in geometry_rows}
        if (len(prior_geometry) != len(geometry_rows) or
                len(prior_geometry) != geometry_report["verified_xyz"] or
                any(row["reaction_id"] not in prior_routes or
                    len(row["xyz_sha256"]) != 64 or not row["xyz"]
                    for row in prior_geometry.values())):
            raise ValueError("prior verified geometry ledger is inconsistent")
        prior_source = {"enumeration": str(prior_enumeration.resolve()),
                        "enumeration_manifest_sha256": _sha(prior_enumeration / "manifest.json"),
                        "geometry_csv": str(prior_geometry_csv.resolve()),
                        "geometry_csv_sha256": _sha(prior_geometry_csv),
                        "geometry_report_sha256": _sha(geometry_report_path),
                        "verified_geometry_routes": len(prior_geometry)}
    pending: list[dict[str, str]] = []
    reused: list[dict[str, str]] = []
    reused_geometry: list[dict[str, str]] = []
    decisions: list[dict[str, Any]] = []
    seen_routes: set[str] = set()
    matched_history: set[tuple[int, int, str]] = set()
    geometry_identity_mismatches: list[str] = []
    for n, route in enumerate(routes):
        if int(route["reaction_index"]) != n or route["reaction_id"] in seen_routes:
            raise ValueError("route indices or identities are inconsistent")
        seen_routes.add(route["reaction_id"])
        pair = pairs.get(route["pair_id"])
        if pair is None or any(route[k] != pair[k] for k in
                               ("ene_id", "diene_id", "ene_smiles", "diene_smiles")):
            raise ValueError("enumerated route does not match its selected pair")
        key = (int(pair["ene_index"]), int(pair["diene_index"]),
               _canonical_unmapped(route["product_smiles"]))
        prior = history.get(key)
        geometry = prior_geometry.get(route["reaction_id"])
        old_route = prior_routes.get(route["reaction_id"])
        geometry_matches = (geometry is not None and old_route is not None and
                            old_route["mapped_reaction_smiles"] == route["mapped_reaction_smiles"] and
                            geometry["pair_id"] == route["pair_id"])
        if geometry is not None and not geometry_matches:
            geometry_identity_mismatches.append(route["reaction_id"])
        if prior is None and not geometry_matches:
            pending_index = len(pending)
            pending.append({**route, "reaction_index": str(pending_index)})
            decisions.append({"original_reaction_index": n,
                              "pending_reaction_index": pending_index,
                              "reaction_id": route["reaction_id"], "pair_id": route["pair_id"],
                              "status": "pending_dpa_optimization", "prior_source_row": "",
                              "prior_mapped_reaction_sha256": "",
                              "prior_geometry_xyz_sha256": ""})
        elif prior is not None:
            matched_history.add(key)
            reused.append(route)
            decisions.append({"original_reaction_index": n,
                              "pending_reaction_index": "",
                              "reaction_id": route["reaction_id"], "pair_id": route["pair_id"],
                              "status": "accepted_prior_dpa_optimization",
                              "prior_source_row": prior["source_row"],
                              "prior_mapped_reaction_sha256": prior["mapped_reaction_sha256"],
                              "prior_geometry_xyz_sha256": ""})
        else:
            assert geometry is not None
            reused.append(route)
            reused_geometry.append({"reaction_index": route["reaction_index"],
                                    **geometry})
            decisions.append({"original_reaction_index": n,
                              "pending_reaction_index": "", "reaction_id": route["reaction_id"],
                              "pair_id": route["pair_id"], "status": "verified_prior_dpa_geometry",
                              "prior_source_row": "",
                              "prior_mapped_reaction_sha256": _sha_text(route["mapped_reaction_smiles"]),
                              "prior_geometry_xyz_sha256": geometry["xyz_sha256"]})
    output.mkdir(parents=True, exist_ok=False)
    fields = list(routes[0])
    _write(output / "pending-routes.csv", pending, fields)
    _write(output / "reused-routes.csv", reused, fields)
    _write(output / "route-task-ledger.csv", decisions, list(decisions[0]))
    if prior_source is not None:
        _write(output / "reused-geometry.csv", reused_geometry,
               ["reaction_index", "pending_index", "reaction_id", "pair_id", "shard",
                "local_index", "xyz", "xyz_sha256"])
    unmatched = [history[key] for key in sorted(history.keys() - matched_history)]
    if history:
        _write(output / "unmatched-prior-routes.csv", unmatched,
               list(next(iter(history.values()))))
    counts = Counter(row["pair_id"] for row in routes)
    reused_counts = Counter(row["pair_id"] for row in reused)
    pair_rows = [{"pair_id": pair_id, "enumerated_routes": count,
                  "reused_routes": reused_counts[pair_id]}
                 for pair_id, count in counts.items()]
    _write(output / "pair-route-counts.csv", pair_rows, list(pair_rows[0]))
    manifest = {
        "schema": "tricycle.dpa-route-reuse/v1", "status": "succeeded",
        "pair_selection_manifest_sha256": _sha(pair_selection / "manifest.json"),
        "enumeration_manifest_sha256": _sha(enumeration / "manifest.json"),
        "selected_pairs": len(pairs), "total_optimization_routes": len(routes),
        "accepted_prior_optimization_routes": len(reused),
        "accepted_historical_routes": len(reused) - len(reused_geometry),
        "reused_verified_geometry_routes": len(reused_geometry),
        "pending_optimization_routes": len(pending),
        "prior_geometry_source": prior_source,
        "prior_geometry_identity_mismatches": geometry_identity_mismatches,
        "historical_routes_outside_native_enumeration": len(unmatched),
        "historical_source": selection_manifest["historical_reuse"],
        "acceptance_scope": "Prior DPA optimization passed source package validation; this is not a unique-imaginary-frequency TS validation",
        "files": {path.name: _sha(path) for path in output.glob("*.csv")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-selection", type=Path, required=True)
    parser.add_argument("--enumeration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-geometry-csv", type=Path)
    parser.add_argument("--prior-enumeration", type=Path)
    args = parser.parse_args()
    print(json.dumps(reconcile_routes(args.pair_selection, args.enumeration, args.output,
                                      args.prior_geometry_csv, args.prior_enumeration), indent=2))


if __name__ == "__main__":
    main()
