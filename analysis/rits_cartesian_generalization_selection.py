"""Select 100 unseen ene/diene pairs across the current screened target space."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger
from tricycle_reactionopt.diels_alder import enumerate_diels_alder_reactions
from tricycle_reactionopt.models import DielsAlderEnumerationRequest, DielsAlderSubstratePair

RDLogger.DisableLog("rdApp.*")
QUOTAS = {0: 5, 20: 15, 40: 15, 60: 15, 80: 15, 100: 15, 120: 15, 140: 5}
PARSER = Chem.SmilesParserParams()
PARSER.removeHs = False


def pair_key(reaction: str) -> str:
    molecule = Chem.MolFromSmiles(reaction.split(">>", 1)[0], PARSER)
    if molecule is None:
        raise ValueError("Invalid mapped reaction reactants")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True)


def training_pairs(path: Path) -> tuple[set[str], set[str], int]:
    pairs: set[str] = set()
    reactions: set[str] = set()
    count = 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            reaction = row["mapped_reaction_smiles"]
            reactions.add(reaction)
            pairs.add(pair_key(reaction))
            count += 1
    return pairs, reactions, count


def substrates(path: Path, role: str) -> dict[int, list[dict[str, str]]]:
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for index, source in enumerate(csv.DictReader(handle)):
            smiles = source["isomeric_smiles"]
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError(f"Invalid selected {role} at index {index}")
            count = Chem.AddHs(molecule).GetNumAtoms()
            grouped[count].append({
                "id": f"{role}-selection-{index:04d}",
                "smiles": smiles,
                "canonical": Chem.MolToSmiles(molecule, isomericSmiles=True),
                "atom_count": str(count),
                "selection_index": str(index),
            })
    return grouped


def size_options(
    ene: dict[int, list[dict[str, str]]],
    diene: dict[int, list[dict[str, str]]], lower: int,
) -> tuple[list[tuple[int, int]], list[int]]:
    options, weights = [], []
    for e_count, enes in ene.items():
        for d_count, dienes in diene.items():
            if lower <= e_count + d_count < lower + 20:
                options.append((e_count, d_count))
                weights.append(len(enes) * len(dienes))
    if not options:
        raise ValueError(f"No target-space substrate combinations for bin {lower}")
    return options, weights


def select(ene_csv: Path, diene_csv: Path, training_csv: Path,
           earlier_csv: Path, output: Path, seed: int) -> None:
    rng = random.Random(seed)
    enes = substrates(ene_csv, "ene")
    dienes = substrates(diene_csv, "diene")
    trained_pairs, trained_reactions, training_rows = training_pairs(training_csv)
    earlier = list(csv.DictReader(earlier_csv.open(newline="", encoding="utf-8")))
    excluded_pairs = trained_pairs | {
        pair_key(row["mapped_reaction_smiles"]) for row in earlier
    }
    chosen_pairs: set[str] = set()
    selected: list[dict[str, str]] = []
    attempts: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    for lower, quota in QUOTAS.items():
        options, weights = size_options(enes, dienes, lower)
        accepted = 0
        while accepted < quota:
            attempts[str(lower)] += 1
            if attempts[str(lower)] > 5000:
                raise RuntimeError(f"Could not fill reaction-size bin {lower}")
            e_size, d_size = rng.choices(options, weights=weights, k=1)[0]
            ene = rng.choice(enes[e_size])
            diene = rng.choice(dienes[d_size])
            key = ".".join(sorted((ene["canonical"], diene["canonical"])))
            if key in excluded_pairs or key in chosen_pairs:
                rejected["pair_seen"] += 1
                continue
            pair = DielsAlderSubstratePair(
                ene_smiles=ene["smiles"], diene_smiles=diene["smiles"],
                ene_id=ene["id"], diene_id=diene["id"],
            )
            try:
                enumeration = enumerate_diels_alder_reactions(
                    DielsAlderEnumerationRequest(pairs=(pair,))
                )
            except Exception:
                rejected["enumeration_error"] += 1
                continue
            if not enumeration.complete or not enumeration.candidates:
                rejected["no_complete_route"] += 1
                continue
            routes = sorted(enumeration.candidates,
                            key=lambda route: route["mapped_reaction_smiles"])
            route = rng.choice(routes)
            reaction = route["mapped_reaction_smiles"]
            if pair_key(reaction) != key or reaction in trained_reactions:
                rejected["reaction_identity"] += 1
                continue
            reactant = Chem.MolFromSmiles(reaction.split(">>", 1)[0],
                                           Chem.SmilesParserParams())
            if reactant is None:
                rejected["reaction_parse"] += 1
                continue
            total = e_size + d_size
            if not (lower <= total < lower + 20):
                raise AssertionError("Selected substrate size changed during enumeration")
            chosen_pairs.add(key)
            selected.append({
                "test_index": "", "atom_bin": f"{lower}-{lower + 19}",
                "atom_count": str(total),
                "heavy_atom_count": str(reactant.GetNumHeavyAtoms()),
                "pair_id": pair.pair_id, "ene_id": str(pair.ene_id),
                "diene_id": str(pair.diene_id),
                "ene_smiles": ene["smiles"], "diene_smiles": diene["smiles"],
                "mapped_reaction_smiles": reaction,
                "reaction_id": str(route["reaction_id"]),
                "ene_site_atom_maps": str(route["ene_site_atom_maps"]),
                "diene_site_atom_maps": str(route["diene_site_atom_maps"]),
                "stereochemistry": str(route["stereochemistry"]),
                "enumerated_routes_for_pair": str(len(routes)),
                "ene_selection_index": ene["selection_index"],
                "diene_selection_index": diene["selection_index"],
            })
            accepted += 1
            print(f"bin={lower}-{lower + 19} accepted={accepted}/{quota}", flush=True)
    selected.sort(key=lambda row: (int(row["atom_count"]), row["pair_id"]))
    for index, row in enumerate(selected):
        row["test_index"] = str(index)
    if len(selected) != 100 or len(chosen_pairs) != 100:
        raise AssertionError("Expected 100 distinct selected substrate pairs")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "selected-routes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    (output / "reactions.smi").write_text(
        "\n".join(row["mapped_reaction_smiles"] for row in selected) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "tricycle.rits-cartesian-pair-generalization-selection/v1",
        "ene_selection": str(ene_csv), "diene_selection": str(diene_csv),
        "training_csv": str(training_csv), "earlier_test_selection": str(earlier_csv),
        "training_rows": training_rows,
        "selected_pairs": 100, "selected_routes": 100,
        "pair_overlap_with_training": 0,
        "pair_overlap_with_earlier_test": 0,
        "exact_reaction_overlap_with_training": 0,
        "seed": seed, "stereochemistry": "reactant-constrained",
        "enumeration": "Complete native Diels-Alder product enumeration, then one seeded route per pair",
        "bin_quotas": {f"{low}-{low + 19}": n for low, n in QUOTAS.items()},
        "bin_counts": dict(sorted(Counter(row["atom_bin"] for row in selected).items())),
        "attempts": dict(attempts), "rejected_candidates": dict(rejected),
    }
    (output / "selection.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ene_csv", "diene_csv", "training_csv", "earlier_csv", "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    select(args.ene_csv, args.diene_csv, args.training_csv,
           args.earlier_csv, args.output, args.seed)
