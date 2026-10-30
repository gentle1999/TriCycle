"""Audit native DA enumeration on a frozen selection without changing that selection.

Writes every product and pathway, with an independent reaction-SMARTS connectivity
cross-check for the class matrix. This is offline validation, not a runtime filter.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from rdkit import Chem, rdBase
from rdkit.Chem import rdChemReactions
from tricycle_reactionopt import (
    DielsAlderEnumerationRequest as Request,
)
from tricycle_reactionopt import (
    DielsAlderSubstratePair as Pair,
)
from tricycle_reactionopt import (
    Reaction,
    da_stereo,
    diels_alder,
    enumerate_diels_alder_reactions,
    screening_rules,
)
from tricycle_reactionopt.screening_rules import ScreeningRules, SubstrateScreener


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def connectivity(mol: Any) -> str:
    mol = Chem.RemoveHs(mol)
    Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def oracle(ene: str, diene: str) -> set[str]:
    """Use RDKit's reaction engine, independently of native bond-edit construction."""
    reactants, sites = [], []
    screener = SubstrateScreener(ScreeningRules())
    for smi, role in ((ene, "ene"), (diene, "diene")):
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSmiles(smi)))
        site = screener.reactive_sites(mol)
        sites.append({min(path, path[::-1]) for path in getattr(site, role)})
        Chem.Kekulize(mol, clearAromaticFlags=True)
        reactants.append(mol)
    expected = set()
    for old, new in [("=", "-"), ("#", "=")]:
        template = rdChemReactions.ReactionFromSmarts(
            f"[#6,#7:1]{old}[#6,#7:2].[#6,#7:3]=[#6,#7:4]-[#6,#7:5]=[#6,#7:6]"
            f">>[#6,#7:1]1{new}[#6,#7:2]-[#6,#7:3]-[#6,#7:4]=[#6,#7:5]-[#6,#7:6]1"
        )
        for (product,) in template.RunReactants(tuple(reactants), maxProducts=0):
            atoms = {
                a.GetIntProp("old_mapno"): a.GetIntProp("react_atom_idx")
                for a in product.GetAtoms()
                if a.HasProp("old_mapno")
            }
            ep, dp = tuple(atoms[i] for i in (1, 2)), tuple(atoms[i] for i in (3, 4, 5, 6))
            if min(ep, ep[::-1]) not in sites[0] or min(dp, dp[::-1]) not in sites[1]:
                continue
            # The reaction engine omits nonparticipating disconnected components.
            for source, path in zip(reactants, (ep, dp), strict=True):
                atom_lists = Chem.GetMolFrags(source)
                fragments = Chem.GetMolFrags(source, asMols=True)
                for atom_list, fragment in zip(atom_lists, fragments, strict=True):
                    if not set(atom_list).intersection(path):
                        product = Chem.CombineMols(product, fragment)
            Chem.SanitizeMol(product)
            expected.add(connectivity(product))
    return expected


def validate_product(row: dict[str, Any]) -> str:
    params: Any = Chem.SmilesParserParams()
    params.removeHs = False
    left, right = [Chem.MolFromSmiles(s, params) for s in row["mapped_reaction_smiles"].split(">>")]
    if left is None or right is None:
        raise ValueError("Product or reactant fails SMILES sanitization")

    def atoms(mol: Any) -> list[tuple[int, int, int, int]]:
        return sorted(
            (a.GetAtomMapNum(), a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge())
            for a in mol.GetAtoms()
        )

    if atoms(left) != atoms(right):
        raise ValueError("Atom, isotope, or charge conservation failed")
    maps = [a.GetAtomMapNum() for a in right.GetAtoms()]
    if min(maps) < 1 or len(set(maps)) != len(maps):
        raise ValueError("Atom maps are not a positive bijection")

    def edges(mol: Any) -> set[tuple[int, ...]]:
        return {
            tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
            for b in mol.GetBonds()
        }

    before, after = edges(left), edges(right)
    e0, e1 = map(int, row["ene_site_atom_maps"].split(";"))
    d0, _, _, d3 = map(int, row["diene_site_atom_maps"].split(";"))
    expected = {tuple(sorted(pair)) for pair in ((e0, d0), (e1, d3))}
    if before - after or after - before != expected:
        raise ValueError("New bonds differ from the declared site connection")
    Reaction.from_rxn_smiles(row["mapped_reaction_smiles"])
    return connectivity(right)


def evaluate(task: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    try:
        pair = Pair(
            ene_smiles=task["ene_smiles"],
            diene_smiles=task["diene_smiles"],
            ene_id=task["ene_id"],
            diene_id=task["diene_id"],
        )
        result = enumerate_diels_alder_reactions(Request((pair,)))
        audit = result.pair_audits[0]
        if not result.complete or audit["pathways_expected"] != audit["pathways_visited"]:
            raise ValueError("Incomplete pathway traversal")
        if any(
            p["stereo_assignments_expected"] != p["stereo_assignments_visited"]
            for p in audit["pathways"]
        ):
            raise ValueError("Incomplete stereo traversal")
        connectivities = {validate_product(row) for row in result.candidates}
        if task["group"] == "class_matrix":
            expected = oracle(task["ene_smiles"], task["diene_smiles"])
            if expected != connectivities:
                raise ValueError(
                    f"Independent connectivity mismatch: missing={sorted(expected - connectivities)}, extra={sorted(connectivities - expected)}"
                )
        return {
            "task": task,
            "audit": audit,
            "products": result.candidates,
            "connectivities": len(connectivities),
            "seconds": time.monotonic() - started,
        }
    except Exception as exc:
        return {"task": task, "error": repr(exc), "seconds": time.monotonic() - started}


def tasks_from_selection(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    rows: dict[str, list[dict[str, str]]] = {}
    classes: dict[str, dict[str, dict[str, str]]] = {}
    for role in ("ene", "diene"):
        with (root / f"selected-{role}.csv").open() as stream:
            rows[role] = list(csv.DictReader(stream))
        classes[role] = {}
        for row in rows[role]:
            classes[role].setdefault(row["class_id"], row)
    tasks: list[dict[str, Any]] = []

    def add(
        group: str,
        ene: str,
        diene: str,
        ene_id: str,
        diene_id: str,
        ec: str = "probe",
        dc: str = "probe",
    ) -> None:
        tasks.append(
            dict(
                check_id=f"check-{len(tasks) + 1:06}",
                group=group,
                ene_smiles=ene,
                diene_smiles=diene,
                ene_id=ene_id,
                diene_id=diene_id,
                ene_class=ec,
                diene_class=dc,
            )
        )

    for row in rows["ene"]:
        for name, probe in (("butadiene", "C=CC=C"), ("cyclopentadiene", "C1C=CC=C1")):
            add(
                f"ene_vs_{name}",
                row["isomeric_smiles"],
                probe,
                row["zinc_id"],
                name,
                ec=row["class_id"],
            )
    for row in rows["diene"]:
        for name, probe in (("ethylene", "C=C"), ("acetylene", "C#C")):
            add(
                f"diene_vs_{name}",
                probe,
                row["isomeric_smiles"],
                name,
                row["zinc_id"],
                dc=row["class_id"],
            )
    for ec, ene in sorted(classes["ene"].items()):
        for dc, diene in sorted(classes["diene"].items()):
            add(
                "class_matrix",
                ene["isomeric_smiles"],
                diene["isomeric_smiles"],
                ene["zinc_id"],
                diene["zinc_id"],
                ec,
                dc,
            )
    return tasks, {
        role: {"molecules": len(rows[role]), "classes": len(classes[role])} for role in rows
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    root, out = Path(config["selection_dir"]), Path(config["output_dir"])
    selection = json.loads((root / "selection.json").read_text())
    if selection["freeze_sha256"] != config["selection_freeze_sha256"]:
        raise ValueError("Selection freeze differs from the requested audit")
    for name, info in selection["outputs"].items():
        if digest(root / name) != info["sha256"]:
            raise ValueError(f"Selection asset changed: {name}")
    frozen_screening = next(
        v for k, v in selection["code_bindings"].items() if k.endswith("/screening_rules.py")
    )
    if digest(screening_rules.__file__) != frozen_screening:
        raise ValueError("Current screening predicates differ from the frozen selection")
    tasks, coverage = tasks_from_selection(root)
    out.mkdir(parents=True, exist_ok=False)
    bindings = {
        str(p): digest(p)
        for p in [
            args.config,
            Path(__file__),
            Path(diels_alder.__file__),
            Path(da_stereo.__file__),
            Path(screening_rules.__file__),
            root / "selection.json",
            root / "selected-ene.csv",
            root / "selected-diene.csv",
        ]
    }
    manifest = {
        "status": "running",
        "config": config,
        "rdkit": rdBase.rdkitVersion,
        "bindings": bindings,
        "coverage": coverage,
        "pair_checks": len(tasks),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    counters: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    groups: dict[str, Counter[str]] = {}
    fields = list(tasks[0]) + [
        "products",
        "connectivities",
        "pathways",
        "assignments",
        "seconds",
        "error",
    ]
    started = time.monotonic()
    with (
        ProcessPoolExecutor(max_workers=config["workers"]) as pool,
        (out / "pairs.csv").open("w", newline="") as pairs,
        gzip.open(out / "products.csv.gz", "wt", newline="") as products,
        gzip.open(out / "pathways.jsonl.gz", "wt") as pathways,
        (out / "failures.jsonl").open("w") as errors,
    ):
        pw = csv.DictWriter(pairs, fields)
        pw.writeheader()
        cw = csv.DictWriter(
            products, ["check_id", "group", *diels_alder.mapped_reaction_csv_fields()]
        )
        cw.writeheader()
        for i, result in enumerate(pool.map(evaluate, tasks, chunksize=10), 1):
            task = result["task"]
            row = {**task, "seconds": round(result["seconds"], 4)}
            group = groups.setdefault(task["group"], Counter())
            group["checks"] += 1
            if "error" in result:
                failures.append(result)
                errors.write(json.dumps(result) + "\n")
                row["error"] = result["error"]
                group["failed"] += 1
            else:
                audit = result["audit"]
                row.update(
                    products=len(result["products"]),
                    connectivities=result["connectivities"],
                    pathways=audit["pathways_visited"],
                    assignments=sum(p["stereo_assignments_visited"] for p in audit["pathways"]),
                )
                for key in ("products", "connectivities", "pathways", "assignments"):
                    counters[key] += row[key]
                    group[key] += row[key]
                cw.writerows(
                    {"check_id": task["check_id"], "group": task["group"], **r}
                    for r in result["products"]
                )
                pathways.write(json.dumps({"task": task, "audit": audit}) + "\n")
                group["complete"] += 1
            pw.writerow(row)
            if i % 500 == 0 or i == len(tasks):
                print(
                    f"{i}/{len(tasks)} checks; {len(failures)} failures; {counters['products']} products",
                    flush=True,
                )
    manifest.update(
        status="passed" if not failures else "failed",
        failed=len(failures),
        counts=dict(counters),
        groups=groups,
        seconds=time.monotonic() - started,
        unique_smiles_pairs=len({(t["ene_smiles"], t["diene_smiles"]) for t in tasks}),
    )
    if any(digest(p) != h for p, h in bindings.items()):
        manifest["status"] = "source_changed_during_audit"
    manifest["outputs"] = {p.name: digest(p) for p in out.iterdir() if p.name != "manifest.json"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    if manifest["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
