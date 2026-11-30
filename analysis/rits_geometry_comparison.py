"""Describe matched native RitS samples without changing acceptance criteria."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from rdkit import Chem


def measure(source: Path, routes: Path, candidates: Path, label: str, count: int):
    path = source / "scripts/check_ts_stereo_constraints.py"
    spec = importlib.util.spec_from_file_location("native_stereo_constraints", path)
    module = importlib.util.module_from_spec(spec)
    # Dataclass annotations in the native module require registration.
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    samples, groups = [], []
    with routes.open(newline="") as handle:
        for route in csv.DictReader(handle):
            index = int(route["reaction_index"])
            reaction = route["mapped_reaction_smiles"]
            reactant, product = [Chem.MolFromSmiles(s, params) for s in reaction.split(">>")]

            def bonds(mol):
                return {tuple(sorted((b.GetBeginAtom().GetAtomMapNum() - 1,
                                      b.GetEndAtom().GetAtomMapNum() - 1)))
                        for b in mol.GetBonds()
                        if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1}

            persistent = np.array(sorted(bonds(reactant) & bonds(product)))
            forming = np.array(sorted(bonds(product) - bonds(reactant)), dtype=int).reshape(-1, 2)
            constraints, _, expected = module.extract_reaction_constraints(reaction)
            group = []
            for seed in range(count):
                numbers, xyz = module.read_xyz(candidates / f"seed_{seed}/rxn_{index:04d}.xyz")
                if not np.array_equal(numbers, expected):
                    raise ValueError(f"Mapped element mismatch: route {index}, seed {seed}")
                passed, _ = module.evaluate_coords(xyz, constraints)
                distances = np.linalg.norm(xyz[persistent[:, 0]] - xyz[persistent[:, 1]], axis=1)
                row = {
                    "checkpoint": label, "reaction_index": index, "pilot_index": int(route["pilot_index"]),
                    "seed": seed, "finite": bool(np.isfinite(xyz).all()), "stereo_pass": bool(passed),
                    "median_persistent_bond_A": float(np.median(distances)),
                    "max_persistent_bond_A": float(distances.max()),
                    "min_persistent_bond_A": float(distances.min()),
                    "any_persistent_bond_over_3A": bool((distances > 3).any()),
                    "any_persistent_bond_below_0_7A": bool((distances < .7).any()),
                    "forming_bond_distances_A": np.linalg.norm(
                        xyz[forming[:, 0]] - xyz[forming[:, 1]], axis=1,
                    ).tolist(),
                }
                group.append(row)
                samples.append(row)
            groups.append({
                "checkpoint": label, "pilot_index": int(route["pilot_index"]), "samples": count,
                "finite": sum(x["finite"] for x in group),
                "native_stereo_pass": sum(x["stereo_pass"] for x in group),
                "any_persistent_bond_over_3A": sum(x["any_persistent_bond_over_3A"] for x in group),
                "any_persistent_bond_below_0_7A": sum(x["any_persistent_bond_below_0_7A"] for x in group),
                "median_of_median_persistent_bond_A": float(np.median([
                    x["median_persistent_bond_A"] for x in group
                ])),
                "stereo_pass_and_all_persistent_bonds_0_7_to_3A": sum(
                    x["stereo_pass"] and not x["any_persistent_bond_over_3A"]
                    and not x["any_persistent_bond_below_0_7A"] for x in group
                ),
            })
    return groups, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "routes", "candidates", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    groups, samples = measure(args.source, args.routes, args.candidates, args.label, args.samples)
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())["groups"]
        if any(g["samples"] != args.samples for g in baseline):
            raise ValueError("Baseline sample counts differ")
        if {g["pilot_index"] for g in baseline} != {g["pilot_index"] for g in groups}:
            raise ValueError("Baseline route identities differ")
        groups = baseline + groups
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = [args.routes, args.source / "scripts/check_ts_stereo_constraints.py"]
    if args.baseline:
        inputs.append(args.baseline)
    result = {"groups": groups, "input_hashes": {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
    }, "scope": "Matched four-route comparison; distance cutoffs are descriptive diagnostics, "
                 "not TS acceptance criteria. No g-xTB ranking, DPA optimization or acquisition restart."}
    (args.output / "comparison-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "comparison-samples.json").write_text(json.dumps(samples, indent=2) + "\n")
    lines = ["# RitS checkpoint geometry comparison", "", result["scope"], "",
             "Persistent bonds are heavy-atom edges shared by reactant and product; newly forming bonds are excluded.",
             "", "| Route | Checkpoint | Samples | Stereo pass | Bond >3 A | Median bond (A) | Stereo + bonds 0.7–3 A |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for route in sorted({g["pilot_index"] for g in groups}):
        for g in (g for g in groups if g["pilot_index"] == route):
            lines.append(f"| {route} | {g['checkpoint']} | {g['samples']} | {g['native_stereo_pass']} | "
                         f"{g['any_persistent_bond_over_3A']} | {g['median_of_median_persistent_bond_A']:.2f} | "
                         f"{g['stereo_pass_and_all_persistent_bonds_0_7_to_3A']} |")
    lines += ["", "Finite coordinates and stereo checks alone do not establish valid TS geometry. "
              "This comparison does not establish generalization across the full target space.", ""]
    (args.output / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
