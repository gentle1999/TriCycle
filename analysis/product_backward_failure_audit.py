"""Offline structural audit of a frozen product-backward result snapshot.

Exploratory tables and molecular depictions only; no screening or execution rule
is changed. Missing routes remain unobserved, and routes are not independent
replicates of substrate performance.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def category(row):
    if row["status"] == "succeeded":
        return "selected"
    error = row.get("error", "")
    if "No product conformer passed" in error:
        return "product_filters"
    if "No optimized reactant conformer" in error:
        return "reactant_pool"
    if "Child exited" in error:
        return "native_crash"
    return "other_failure"


def features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Unparseable source SMILES: {smiles}")
    return {
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "molecular_weight": round(Descriptors.MolWt(mol), 3),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(
            mol, rdMolDescriptors.NumRotatableBondsOptions.NonStrict
        ),
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "largest_ring": max(map(len, mol.GetRingInfo().AtomRings()), default=0),
        "bridgehead_atoms": rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
        "spiro_atoms": rdMolDescriptors.CalcNumSpiroAtoms(mol),
        "rge3_atoms": len(mol.GetSubstructMatches(Chem.MolFromSmarts("[R{3-}]"))),
        "stereocenters": len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
        "phosphorus": sum(a.GetSymbol() == "P" for a in mol.GetAtoms()),
        "sulfur": sum(a.GetSymbol() == "S" for a in mol.GetAtoms()),
    }


def grid(rows, output, title_prefix):
    mols, labels = [], []
    for row in rows:
        mol = Chem.MolFromSmiles(row["smiles"])
        mols.append(mol)
        labels.append(
            f"{title_prefix} {row['label']} | {row['id'].split('-')[1][:6]} | ZINC {row['zinc_id']}\n"
            f"TS selected / failed: {row['selected']} / {row['failed']} | partners: {row['partners']}\n"
            f"Bridgeheads: {row['bridgehead_atoms']} | R>=3: {row['rge3_atoms']} | heavy: {row['heavy_atoms']}"
        )
    opts = Draw.rdMolDraw2D.MolDrawOptions()
    opts.legendFontSize = 17
    opts.legendFraction = 0.25
    opts.padding = 0.08
    Draw.MolsToGridImage(
        mols, molsPerRow=3, subImgSize=(520, 420), legends=labels, drawOptions=opts
    ).save(output.with_suffix(".png"))
    output.with_suffix(".svg").write_text(
        Draw.MolsToGridImage(
            mols, molsPerRow=3, subImgSize=(520, 420), legends=labels, drawOptions=opts, useSVG=True
        )
    )


def site_gallery(molecules, records, specification, output):
    """Render explicitly chosen diene examples with mapped reaction sites."""
    provenance = []
    for group in specification:
        mols, legends, highlights, colors = [], [], [], []
        for item in group["examples"]:
            source = molecules[item["id"]]
            route = next(r for r in records if r["diene_id"] == item["id"])
            maps = {int(n) for n in route["diene_site_atom_maps"].split(";")}
            reactants = Chem.MolFromSmiles(route["mapped_reaction_smiles"].split(">>")[0])
            mol = next(
                m
                for m in Chem.GetMolFrags(reactants, asMols=True)
                if maps <= {a.GetAtomMapNum() for a in m.GetAtoms()}
            )
            site = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() in maps}
            assert len(site) == 4
            atom_colors = {i: (0.68, 0.83, 1.0) for i in site}
            for ring in mol.GetRingInfo().AtomRings():
                if len(ring) == 5 and site <= set(ring):
                    for i in set(ring) - site:
                        atom_colors[i] = (1.0, 0.77, 0.42)
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            mols.append(mol)
            highlights.append(list(atom_colors))
            colors.append(atom_colors)
            legends.append(
                f"{item['label']}: {item['caption']} | ZINC {source['zinc_id']}\n"
                f"TS selected / failed: {source['selected']} / {source['failed']}\n"
                f"Heavy atoms: {source['heavy_atoms']} | rotatable bonds: {source['rotatable_bonds']}"
            )
            provenance.append(
                {
                    **item,
                    **source,
                    "representative_route": route["reaction_index"],
                    "highlighted_atom_maps": sorted(maps),
                }
            )
        options = Draw.rdMolDraw2D.MolDrawOptions()
        options.legendFontSize = 19
        options.legendFraction = 0.22
        options.padding = 0.1
        kwargs = dict(
            molsPerRow=2,
            subImgSize=(620, 410),
            legends=legends,
            highlightAtomLists=highlights,
            highlightAtomColors=colors,
            highlightBondLists=[[] for _ in mols],
            drawOptions=options,
        )
        Draw.MolsToGridImage(mols, **kwargs).save(output / f"{group['name']}.png")
        (output / f"{group['name']}.svg").write_text(
            Draw.MolsToGridImage(mols, useSVG=True, **kwargs)
        )
    (output / "typical-structure-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


def nonbridge_associations(records, molecules, output):
    """Describe site chemistry after excluding bridges in both substrates."""
    rows = [
        r
        for r in records
        if not any(molecules[r[f"{role}_id"]]["bridgehead_atoms"] for role in ("ene", "diene"))
    ]
    counts = collections.defaultdict(collections.Counter)
    identities = collections.defaultdict(set)
    for row in rows:
        for role in ("ene", "diene"):
            mol = molecules[row[f"{role}_id"]]
            for feature, threshold in (
                ("heavy_atoms", 30),
                ("rotatable_bonds", 8),
                ("stereocenters", 4),
                ("rings", 4),
            ):
                key = (role, f"{feature} >= {threshold}", str(mol[feature] >= threshold))
                counts[key][category(row)] += 1
                identities[key].add(mol["id"])
        reactants = Chem.MolFromSmiles(row["mapped_reaction_smiles"].split(">>")[0])
        mapping = {a.GetAtomMapNum(): a.GetIdx() for a in reactants.GetAtoms()}
        site = {mapping[int(n)] for n in row["diene_site_atom_maps"].split(";")}
        rings = [ring for ring in reactants.GetRingInfo().AtomRings() if site <= set(ring)]
        five = [ring for ring in rings if len(ring) == 5]
        labels = {
            "four_site_atoms_in_five_member_ring": str(bool(five)),
            "four_site_atoms_in_six_member_ring": str(any(len(ring) == 6 for ring in rings)),
        }
        if five:
            # The fifth atom is outside the reacting four-atom diene segment;
            # whole-molecule sulfur content is a different descriptor.
            atom = next(iter(set(five[0]) - site))
            labels["fifth_atom_of_five_member_ring"] = reactants.GetAtomWithIdx(atom).GetSymbol()
        for name, value in labels.items():
            key = ("diene_site", name, value)
            counts[key][category(row)] += 1
            identities[key].add(row["diene_id"])
    table = []
    for (role, feature, value), count in counts.items():
        n = sum(count.values())
        table.append(
            {
                "role": role,
                "feature": feature,
                "value": value,
                "molecules": len(identities[(role, feature, value)]),
                "routes": n,
                "selected": count["selected"],
                "failed": n - count["selected"],
                "failure_fraction": (n - count["selected"]) / n,
                "reactant_pool": count["reactant_pool"],
                "product_filters": count["product_filters"],
                "native_crash": count["native_crash"],
                "other_failure": count["other_failure"],
            }
        )
    write_csv(output / "nonbridge-associations.csv", table)
    return {
        "routes": len(rows),
        "failed": sum(r["status"] != "succeeded" for r in rows),
        "exclusion": "Either substrate has RDKit bridgehead atoms",
        "associations": table,
    }


def audit(snapshot, pairs_path, routes_path, selection, output):
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(snapshot, "rt") as stream:
        entries = [json.loads(x) for x in stream]
    header = entries[0]
    records = [x["record"] for x in entries if x["type"] == "route"]
    by_index = {int(r["reaction_index"]): r for r in records}
    assert len(by_index) == len(records)
    pairs = {r["pair_id"]: r for r in read_csv(pairs_path)}
    plan_counts = collections.Counter()
    for row in read_csv(routes_path):
        plan_counts[row["pair_id"]] += 1
        if int(row["reaction_index"]) in by_index:
            assert by_index[int(row["reaction_index"])]["reaction_id"] == row["reaction_id"]
    selected = {}
    for role in ("ene", "diene"):
        selected[role] = {
            r["isomeric_smiles"]: r for r in read_csv(selection / f"selected-{role}.csv")
        }
    molecules = {}
    for pair in pairs.values():
        for role in ("ene", "diene"):
            key = pair[f"{role}_id"]
            smiles = pair[f"{role}_smiles"]
            if key not in molecules:
                stock = selected[role][smiles]
                molecules[key] = {
                    "id": key,
                    "role": role,
                    "smiles": smiles,
                    "zinc_id": stock["zinc_id"],
                    "class_id": pair[f"{role}_class"],
                    **features(smiles),
                }
    per_molecule = collections.defaultdict(list)
    per_pair = collections.defaultdict(list)
    for row in records:
        per_pair[row["pair_id"]].append(row)
        for role in ("ene", "diene"):
            per_molecule[row[f"{role}_id"]].append(row)
    pair_stats = []
    for key, pair in pairs.items():
        rows = per_pair[key]
        ok = sum(r["status"] == "succeeded" for r in rows)
        pair_stats.append(
            {
                "pair_id": key,
                "ene_id": pair["ene_id"],
                "diene_id": pair["diene_id"],
                "planned_routes": plan_counts[key],
                "completed": len(rows),
                "selected": ok,
                "failed": len(rows) - ok,
                "all_routes_terminal": len(rows) == plan_counts[key],
            }
        )
    for key, mol in molecules.items():
        rows = per_molecule[key]
        counts = collections.Counter(category(r) for r in rows)
        mol.update(
            observed=len(rows),
            selected=counts["selected"],
            failed=len(rows) - counts["selected"],
            partners=len({r["pair_id"] for r in rows}),
            successful_partners=len({r["pair_id"] for r in rows if r["status"] == "succeeded"}),
            product_filters=counts["product_filters"],
            reactant_pool=counts["reactant_pool"],
            native_crash=counts["native_crash"],
            other_failure=counts["other_failure"],
        )
    predicates = {
        "bridgehead_atoms > 0": lambda m: m["bridgehead_atoms"] > 0,
        "bridgehead_atoms >= 4": lambda m: m["bridgehead_atoms"] >= 4,
        "bridgeheads > 0 AND stereocenters >= 3": lambda m: (
            m["bridgehead_atoms"] > 0 and m["stereocenters"] >= 3
        ),
        "R>=3 atom count > 0": lambda m: m["rge3_atoms"] > 0,
        "rings >= 4": lambda m: m["rings"] >= 4,
        "heavy_atoms >= 30": lambda m: m["heavy_atoms"] >= 30,
        "rotatable_bonds >= 8": lambda m: m["rotatable_bonds"] >= 8,
        "stereocenters >= 4": lambda m: m["stereocenters"] >= 4,
        "phosphorus > 0": lambda m: m["phosphorus"] > 0,
    }
    feature_stats = []
    for role in ("ene", "diene"):
        for name, predicate in predicates.items():
            for value in (True, False):
                members = [
                    m for m in molecules.values() if m["role"] == role and predicate(m) == value
                ]
                ids = {m["id"] for m in members}
                tested = [m for m in members if m["observed"]]
                complete_pairs = [
                    p for p in pair_stats if p["all_routes_terminal"] and p[f"{role}_id"] in ids
                ]
                feature_stats.append(
                    {
                        "role": role,
                        "feature": name,
                        "value": value,
                        "selected_space_molecules": len(members),
                        "observed_molecules": len(tested),
                        "molecules_with_any_success": sum(m["selected"] > 0 for m in tested),
                        "observed_routes": sum(m["observed"] for m in tested),
                        "failed_routes": sum(m["failed"] for m in tested),
                        "complete_pairs": len(complete_pairs),
                        "all_failed_complete_pairs": sum(
                            p["selected"] == 0 for p in complete_pairs
                        ),
                    }
                )
    classes = []
    for role in ("ene", "diene"):
        for c in sorted({m["class_id"] for m in molecules.values() if m["role"] == role}):
            ms = [m for m in molecules.values() if m["role"] == role and m["class_id"] == c]
            if not sum(m["observed"] for m in ms):
                continue
            classes.append(
                {
                    "role": role,
                    "class_id": c,
                    "observed_molecules": sum(m["observed"] > 0 for m in ms),
                    "observed_routes": sum(m["observed"] for m in ms),
                    "failed_routes": sum(m["failed"] for m in ms),
                }
            )
    top_ene = sorted(
        [m for m in molecules.values() if m["role"] == "ene" and m["failed"] > 0],
        key=lambda m: (-m["failed"], m["id"]),
    )[:5]
    controls = sorted(
        [
            m
            for m in molecules.values()
            if m["role"] == "ene" and m["bridgehead_atoms"] > 0 and m["selected"] > 0
        ],
        key=lambda m: -m["selected"],
    )
    ene_gallery = top_ene + controls[:1]
    for i, row in enumerate(ene_gallery):
        row["label"] = f"E{i + 1}"
    grid(ene_gallery, output / "ene-structures", "Ene")
    diene_gallery = sorted(
        [m for m in molecules.values() if m["role"] == "diene" and m["failed"] > 0],
        key=lambda m: (-m["failed"], m["id"]),
    )[:6]
    for i, row in enumerate(diene_gallery):
        row["label"] = f"D{i + 1}"
    grid(diene_gallery, output / "diene-structures", "Diene")
    write_csv(
        output / "substrate-features.csv",
        [{k: v for k, v in m.items() if k != "label"} for m in molecules.values()],
    )
    write_csv(output / "pair-outcomes.csv", pair_stats)
    write_csv(output / "feature-associations.csv", feature_stats)
    write_csv(output / "class-outcomes.csv", classes)
    write_csv(
        output / "structure-gallery.csv",
        [{**m, "label": m.get("label", "")} for m in ene_gallery + diene_gallery],
    )
    # Site-resolved route examples: show a failed route and a selected sibling
    # from the same substrate pair where available, avoiding molecule-level blame.
    examples = []
    for group in (ene_gallery, diene_gallery):
        for molecule in group:
            rows = per_molecule[molecule["id"]]
            failure = next((r for r in rows if r["status"] == "failed"), None)
            if failure is None:
                continue
            sibling = next(
                (r for r in per_pair[failure["pair_id"]] if r["status"] == "succeeded"), None
            )
            examples.append(
                {
                    "label": molecule["label"],
                    "molecule_id": molecule["id"],
                    "failed_route": failure,
                    "successful_sibling": sibling,
                }
            )
    (output / "route-examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    comparisons = [e for e in examples if e["successful_sibling"] is not None][:2]
    comparison_mols, comparison_labels = [], []
    for example in comparisons:
        fail, success = example["failed_route"], example["successful_sibling"]
        for label, smiles in (
            (f"{example['label']}: ene", fail["ene_smiles"]),
            (f"{example['label']}: diene", fail["diene_smiles"]),
            (f"Failed route {fail['reaction_index']}: product", fail["product_smiles"]),
            (f"Selected route {success['reaction_index']}: product", success["product_smiles"]),
        ):
            mol = Chem.MolFromSmiles(smiles)
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            comparison_mols.append(mol)
            comparison_labels.append(label)
    Draw.MolsToGridImage(
        comparison_mols, molsPerRow=4, subImgSize=(500, 400), legends=comparison_labels
    ).save(output / "same-pair-comparison.png")
    hypothetical = []
    for name, predicate in predicates.items():
        excluded = {key for key, m in molecules.items() if predicate(m)}
        affected = [r for r in records if r["ene_id"] in excluded or r["diene_id"] in excluded]
        hypothetical.append(
            {
                "hypothetical_exclusion": name,
                "excluded_substrates": len(excluded),
                "observed_failed_routes_removed": sum(r["status"] != "succeeded" for r in affected),
                "observed_selected_routes_lost": sum(r["status"] == "succeeded" for r in affected),
            }
        )
    write_csv(output / "hypothetical-exclusions.csv", hypothetical)
    # Counterfactual exclusions are descriptive only, not runtime policy changes.
    summary = {
        "snapshot_at": header["snapshot_started_at"],
        "routes": len(records),
        "statuses": dict(collections.Counter(r["status"] for r in records)),
        "failure_categories": dict(collections.Counter(category(r) for r in records)),
        "observed_substrates": {
            role: sum(m["observed"] > 0 for m in molecules.values() if m["role"] == role)
            for role in ("ene", "diene")
        },
        "planned_substrates": len(molecules),
        "observed_pairs": sum(bool(rows) for rows in per_pair.values()),
        "complete_pairs": sum(p["all_routes_terminal"] for p in pair_stats),
        "complete_pairs_with_success": sum(
            p["all_routes_terminal"] and p["selected"] > 0 for p in pair_stats
        ),
        "mixed_pairs": sum(p["selected"] > 0 and p["failed"] > 0 for p in pair_stats),
        "failed_routes_in_pairs_with_success": sum(
            p["failed"] for p in pair_stats if p["selected"] > 0
        ),
        "top_ene_gallery": ene_gallery,
        "top_diene_gallery": diene_gallery,
        "bridgehead_ene_controls": controls,
        "rdkit_version": rdBase.rdkitVersion,
        "rotatable_bond_definition": "RDKit NonStrict",
        "no_policy_changes": True,
        "nonbridge_audit": nonbridge_associations(records, molecules, output),
        "sources": {
            "snapshot": {"path": str(snapshot), "sha256": sha(snapshot)},
            "pairs": {"path": str(pairs_path), "sha256": sha(pairs_path)},
            "routes": {"path": str(routes_path), "sha256": sha(routes_path)},
            "analysis_source_sha256": sha(Path(__file__)),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k
                not in {
                    "top_ene_gallery",
                    "top_diene_gallery",
                    "bridgehead_ene_controls",
                    "sources",
                    "nonbridge_audit",
                }
            },
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "pairs", "routes", "selection", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    audit(a.snapshot, a.pairs, a.routes, a.selection, a.output)


if __name__ == "__main__":
    main()
