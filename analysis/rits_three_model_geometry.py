"""Score matched, unoptimized RitS TS guesses across three checkpoints."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_ts_stereo_constraints import (  # type: ignore[import-not-found]
    evaluate_coords,
    extract_reaction_constraints,
    read_xyz,
)
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
MODELS = ("zero-shot", "epoch213", "combined-current")
SAMPLES = 100


def heavy_bonds(molecule: Chem.Mol) -> set[tuple[int, int]]:
    return {
        tuple(sorted((bond.GetBeginAtom().GetAtomMapNum() - 1,
                      bond.GetEndAtom().GetAtomMapNum() - 1)))
        for bond in molecule.GetBonds()
        if bond.GetBeginAtom().GetAtomicNum() > 1
        and bond.GetEndAtom().GetAtomicNum() > 1
    }


def geometry_row(root: Path, route: dict[str, str], model: str, seed: int,
                 persistent: np.ndarray, forming: np.ndarray,
                 constraints: object, expected: np.ndarray) -> dict[str, object]:
    index = int(route["test_index"])
    path = root / model / f"seed_{seed}" / f"rxn_{index:04d}.xyz"
    result: dict[str, object] = {
        "model": model, "test_index": index, "seed": seed,
        "atom_bin": route["atom_bin"], "atom_count": int(route["atom_count"]),
        "pair_id": route["pair_id"], "output_xyz": str(path.relative_to(root)),
        "finite": False, "stereo_pass": False, "geometry_intact": False,
        "median_persistent_heavy_bond_A": "", "min_persistent_heavy_bond_A": "",
        "max_persistent_heavy_bond_A": "", "max_heavy_radius_A": "",
        "forming_bond_distances_A": "", "error": "",
    }
    try:
        numbers, xyz = read_xyz(path)
        if not np.array_equal(numbers, expected) or xyz.shape != (len(expected), 3):
            raise ValueError("XYZ atom numbers/order differ from the mapped reaction")
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite XYZ coordinates")
        result["finite"] = True
        stereo_pass, _details = evaluate_coords(xyz, constraints)
        result["stereo_pass"] = bool(stereo_pass)
        distances = np.linalg.norm(xyz[persistent[:, 0]] - xyz[persistent[:, 1]], axis=1)
        if not len(distances):
            raise ValueError("No persistent heavy bonds")
        result["median_persistent_heavy_bond_A"] = float(np.median(distances))
        result["min_persistent_heavy_bond_A"] = float(distances.min())
        result["max_persistent_heavy_bond_A"] = float(distances.max())
        heavy = np.flatnonzero(numbers > 1)
        centered = xyz[heavy] - xyz[heavy].mean(axis=0)
        result["max_heavy_radius_A"] = float(np.linalg.norm(centered, axis=1).max())
        formed = np.linalg.norm(xyz[forming[:, 0]] - xyz[forming[:, 1]], axis=1)
        result["forming_bond_distances_A"] = json.dumps(formed.tolist())
        result["geometry_intact"] = bool(stereo_pass and
                                         (distances >= 0.7).all() and
                                         (distances <= 3.0).all())
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def main(root: Path, expected_routes: int) -> None:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    with (root / "selected-routes.csv").open(newline="", encoding="utf-8") as handle:
        routes = list(csv.DictReader(handle))
    if len(routes) != expected_routes or [int(route["test_index"]) for route in routes] != list(range(expected_routes)):
        raise ValueError(f"Expected {expected_routes} indexed selected routes")
    rows: list[dict[str, object]] = []
    for route in routes:
        rxn = route["mapped_reaction_smiles"]
        reactant, product = [Chem.MolFromSmiles(part, params) for part in rxn.split(">>")]
        if reactant is None or product is None:
            raise ValueError("Invalid mapped reaction")
        rb, pb = heavy_bonds(reactant), heavy_bonds(product)
        persistent = np.array(sorted(rb & pb), dtype=int).reshape(-1, 2)
        forming = np.array(sorted(pb - rb), dtype=int).reshape(-1, 2)
        if len(forming) != 2 or not len(persistent):
            raise ValueError(f"Unexpected reaction bonds for route {route['test_index']}")
        constraints, _skipped, expected = extract_reaction_constraints(rxn)
        for model in MODELS:
            for seed in range(SAMPLES):
                rows.append(geometry_row(root, route, model, seed,
                                         persistent, forming, constraints, expected))
    with gzip.open(root / "samples.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_route: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_route[(str(row["model"]), int(row["test_index"]))].append(row)
    route_summary: list[dict[str, object]] = []
    for route in routes:
        index = int(route["test_index"])
        for model in MODELS:
            group = by_route[(model, index)]
            medians = [float(x["median_persistent_heavy_bond_A"]) for x in group
                       if x["median_persistent_heavy_bond_A"] != ""]
            radii = [float(x["max_heavy_radius_A"]) for x in group
                     if x["max_heavy_radius_A"] != ""]
            route_summary.append({
                "model": model, "test_index": index, "atom_bin": route["atom_bin"],
                "atom_count": int(route["atom_count"]), "pair_id": route["pair_id"],
                "ene_seen_in_training": route.get("ene_seen_in_training", ""),
                "diene_seen_in_training": route.get("diene_seen_in_training", ""),
                "samples": len(group), "finite": sum(bool(x["finite"]) for x in group),
                "stereo_pass": sum(bool(x["stereo_pass"]) for x in group),
                "geometry_intact": sum(bool(x["geometry_intact"]) for x in group),
                "median_persistent_heavy_bond_A": statistics.median(medians) if medians else "",
                "median_max_heavy_radius_A": statistics.median(radii) if radii else "",
                "errors": sum(bool(x["error"]) for x in group),
            })
    with (root / "route-summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(route_summary[0]))
        writer.writeheader()
        writer.writerows(route_summary)
    by_bin: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in route_summary:
        by_bin[(str(row["model"]), str(row["atom_bin"]))].append(row)
    bins: list[dict[str, object]] = []
    for atom_bin in sorted({route["atom_bin"] for route in routes},
                           key=lambda value: int(value.split("-")[0])):
        for model in MODELS:
            group = by_bin[(model, atom_bin)]
            bins.append({
                "atom_bin": atom_bin, "model": model, "pairs": len(group),
                "samples": sum(int(x["samples"]) for x in group),
                "finite": sum(int(x["finite"]) for x in group),
                "stereo_pass": sum(int(x["stereo_pass"]) for x in group),
                "geometry_intact": sum(int(x["geometry_intact"]) for x in group),
                "geometry_intact_fraction": sum(int(x["geometry_intact"]) for x in group)
                / sum(int(x["samples"]) for x in group),
                "median_route_max_heavy_radius_A": statistics.median(
                    float(x["median_max_heavy_radius_A"]) for x in group
                    if x["median_max_heavy_radius_A"] != ""
                ),
            })
    with (root / "bin-summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bins[0]))
        writer.writeheader()
        writer.writerows(bins)
    failures = sum(bool(row["error"]) for row in rows)
    summary = {
        "schema": "tricycle.rits-pair-generalization/v1",
        "scope": f"{len(routes)} selected substrate pairs, one path per pair; 100 paired seeds per model; 16 native inference steps",
        "models": list(MODELS), "routes": len(routes), "seeds": SAMPLES,
        "expected_outputs_per_model": len(routes) * SAMPLES,
        "output_errors": failures,
        "geometry_intact_definition": "Finite mapped XYZ, native stereo pass, and every persistent heavy bond from 0.7 to 3.0 angstrom; descriptive only",
        "optimization_or_repair": False,
        "bin_summary": bins,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"routes": len(routes), "output_errors": failures,
                      "bin_summary": bins}, indent=2), flush=True)
    if failures:
        raise ValueError(f"{failures} missing or malformed model outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected-routes", type=int, required=True)
    args = parser.parse_args()
    main(args.root, args.expected_routes)
