"""Estimate a smaller campaign from the frozen asymmetric-P95 substrate selection."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from rdkit import Chem
from tricycle_reactionopt.stratified_substrate_selection import allocate_quotas


def atom_histograms(selection: Path) -> tuple[dict, dict, dict]:
    quotas = list(csv.DictReader((selection / "class-quotas.csv").open(newline="")))
    old: dict[str, Counter[int]] = {}
    new: dict[str, Counter[int]] = {}
    selection_summary = {}
    for role, old_target, cap in (("ene", 2000, 34), ("diene", 5000, 30)):
        class_rows = [row for row in quotas if row["role"] == role]
        inventory = {
            row["class_id"]: int(row["available_stereoisomers"])
            for row in class_rows
        }
        quota = allocate_quotas(inventory, 960, 5)
        old_quota = {row["class_id"]: int(row["quota"]) for row in class_rows}
        if any(quota[key] > old_quota[key] for key in quota):
            raise ValueError("A new class quota exceeds the frozen selection")
        with (selection / f"selected-{role}.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != old_target:
            raise ValueError(f"Unexpected frozen {role} count")
        chosen = [
            row for row in rows
            if row["selection_mode"] == "fixed"
            or int(row["pick_rank"]) <= quota[row["class_id"]]
        ]
        if len(chosen) != 1000:
            raise ValueError(f"Reweighted {role} count is not 1000")
        affected = {
            row["class_id"] for row in class_rows
            if old_quota[row["class_id"]] == inventory[row["class_id"]]
            and quota[row["class_id"]] < old_quota[row["class_id"]]
        }
        selection_summary[role] = {
            "old_count": len(rows),
            "new_count": len(chosen),
            "fixed_count": sum(row["selection_mode"] == "fixed" for row in chosen),
            "new_classes": len({row["class_id"] for row in chosen}),
            "old_all_members_classes_with_smaller_new_quota": len(affected),
            "old_all_members_rows_used_as_prefix_proxy": sum(
                row["class_id"] in affected for row in chosen
            ),
        }
        for label, items, destination in (("old", rows, old), ("new", chosen, new)):
            histogram: Counter[int] = Counter()
            for row in items:
                molecule = Chem.MolFromSmiles(row["isomeric_smiles"])
                if molecule is None:
                    raise ValueError("Frozen selection contains an invalid SMILES")
                heavy = molecule.GetNumHeavyAtoms()
                if heavy != int(row["heavy_atom_count"]) or heavy > cap:
                    raise ValueError("Frozen selection violates its role-specific cap")
                histogram[Chem.AddHs(molecule).GetNumAtoms()] += 1
            destination[role] = histogram
            selection_summary[role][f"{label}_mean_all_atoms"] = sum(
                atoms * count for atoms, count in histogram.items()
            ) / sum(histogram.values())
    return old, new, selection_summary


def pair_moment(ene: Counter[int], diene: Counter[int], exponent: float) -> float:
    return sum(
        ene_count * diene_count * (ene_atoms + diene_atoms) ** exponent
        for ene_atoms, ene_count in ene.items()
        for diene_atoms, diene_count in diene.items()
    ) / (sum(ene.values()) * sum(diene.values()))


def estimate(selection: Path, old_costs: Path, old_estimate: Path,
             gaussian_fits: Path, orca_fit: Path, out: Path) -> None:
    old, new, selection_summary = atom_histograms(selection)
    source = json.loads(old_estimate.read_text())
    cap34 = next(item for item in source["cutoffs"] if item["cutoff"] == 34)
    expected_mean = cap34["scenarios"]["selected_subset"]["mean_pair_atoms"]
    old_mean = pair_moment(old["ene"], old["diene"], 1)
    if abs(old_mean - expected_mean) > 0.001:
        raise ValueError("Frozen selected-pair distribution does not reconcile")
    with old_costs.open(newline="") as handle:
        cost_row = next(
            row for row in csv.DictReader(handle) if row["heavy_atom_cap"] == "34"
        )
    fits = {
        row["platform"]: row["exponent"]
        for row in json.loads(gaussian_fits.read_text())
        if row["predictor"] == "atoms"
    }
    orca_exponent = json.loads(orca_fit.read_text())["exponent"]
    orca_ratio = pair_moment(new["ene"], new["diene"], orca_exponent) / pair_moment(
        old["ene"], old["diene"], orca_exponent
    )
    rows = []
    ratios = {}
    for platform, prefix in (("HPC", ""), ("Bohr efficiency", "bohr_")):
        fitted_platform = "HPC" if platform == "HPC" else "Bohr"
        gaussian_ratio = pair_moment(
            new["ene"], new["diene"], fits[fitted_platform]
        ) / pair_moment(old["ene"], old["diene"], fits[fitted_platform])
        ratios[platform] = {"gaussian": gaussian_ratio, "orca": orca_ratio}
        reference = cap34["scenarios"]["selected_subset"]["platform"][fitted_platform]
        substrate = float(cost_row[f"{prefix}substrate_core_hours"]) * 2 / 7
        for ts_conformers in (100_000, 200_000):
            for path_policy, paths in (
                ("10 TS/path", ts_conformers // 10),
                ("100k paths", 100_000),
            ):
                components = {
                    "substrate_core_hours_proxy": substrate,
                    "ts_g16_core_hours": reference["ts_g16_core_hours"]
                    * gaussian_ratio * ts_conformers / 1_000_000,
                    "ts_orca_core_hours": reference["ts_orca_core_hours"]
                    * orca_ratio * ts_conformers / 1_000_000,
                    "product_g16_core_hours": reference["product_g16_core_hours"]
                    * gaussian_ratio * paths / 1_000_000,
                    "product_orca_core_hours": reference["product_orca_core_hours"]
                    * orca_ratio * paths / 1_000_000,
                }
                total = sum(components.values())
                rows.append({
                    "platform_efficiency": platform,
                    "path_policy": path_policy,
                    "ts_conformers": ts_conformers,
                    "reaction_paths": paths,
                    "product_conformers": paths,
                    **components,
                    "total_core_hours": total,
                    "total_cny_at_0.04": total * .04,
                    "weekly_core_hours_for_90_days": total * 7 / 90,
                    "weeks_at_400k_core_hours": total / 400_000,
                })
    out.mkdir(parents=True, exist_ok=True)
    with (out / "asymmetric-p95-scenarios.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "asymmetric-p95-method.json").write_text(json.dumps({
        "selection_source": str(selection),
        "old_cost_source": str(old_costs),
        "old_estimate_source": str(old_estimate),
        "gaussian_fit_source": str(gaussian_fits),
        "orca_fit_source": str(orca_fit),
        "ene_heavy_atom_cap": 34,
        "diene_heavy_atom_cap": 30,
        "selection_proxy": "Reallocate 960 stock seats per role with the original quota method; retain the first frozen pick ranks and all 40 fixed identities per role.",
        "substrate_proxy": "Scale the old equal-cap-34 substrate component by 2000/7000; this is a small approximate budget component.",
        "new_mean_pair_atoms": pair_moment(new["ene"], new["diene"], 1),
        "old_mean_pair_atoms": old_mean,
        "selection_summary": selection_summary,
        "moment_ratios": ratios,
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "old-costs", "old-estimate", "gaussian-fits",
                 "orca-fit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    estimate(args.selection, args.old_costs, args.old_estimate,
             args.gaussian_fits, args.orca_fit, args.out)


if __name__ == "__main__":
    main()
