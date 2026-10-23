"""Extract an auditable, offline DA literature inventory from downloaded evidence.

This is retrospective data preparation, not a reaction-screening decision engine.
Run from the repository root with explicit source and output directories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdChemReactions


def canonical(smiles: str) -> str:
    """Remove mapping and explicit ordinary H; preserve source stereochemistry."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)


def connectivity(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def resonance_forms(
    mol: Chem.Mol, max_structures: int = 128, aromatic_only: bool = False,
) -> list[Chem.Mol]:
    """Preserve explicit Kekule alternatives without reselecting one assignment.

    These are resonance descriptions of the observed graph, not tautomers or
    generated endpoints. A saturated enumeration remains unresolved rather than
    being interpreted as an exhaustive search.
    """
    if max_structures < 2:
        raise ValueError("resonance_limit_must_exceed_one")
    base = Chem.Mol(mol)
    Chem.Kekulize(base, clearAromaticFlags=True)
    result = [base]
    if aromatic_only and not any(a.GetIsAromatic() for a in mol.GetAtoms()):
        return result
    supplier = Chem.ResonanceMolSupplier(mol, Chem.KEKULE_ALL, maxStructs=max_structures)
    if len(supplier) == max_structures:
        raise ValueError("resonance_enumeration_limit")
    for form in supplier:
        if form is None:
            continue
        # The supplier already assigns explicit bond orders. Kekulizing it
        # again can canonicalize distinct assignments back to the same form.
        for atom in form.GetAtoms():
            atom.SetIsAromatic(False)
        for bond in form.GetBonds():
            bond.SetIsAromatic(False)
        result.append(form)
    return result


def da_roles(reaction: str) -> tuple[str, str]:
    """Identify intermolecular 4+2 components from mapped bond changes.

    Graph changes establish the reaction class, not a concerted mechanism.
    Unsupported/intramolecular/ambiguous records raise instead of guessing.
    """
    lhs, rhs = reaction.split(">>")
    reactant = Chem.MolFromSmiles(lhs)
    product = Chem.MolFromSmiles(rhs)
    if reactant is None or product is None:
        raise ValueError("Invalid reaction SMILES")
    for mol in (reactant, product):
        Chem.Kekulize(mol, clearAromaticFlags=True)
    fragments = Chem.GetMolFrags(reactant)
    if len(fragments) != 2:
        raise ValueError("Not exactly two reactant components")
    maps = {a.GetAtomMapNum(): a.GetIdx() for a in reactant.GetAtoms() if a.GetAtomicNum() != 1}
    if 0 in maps or len(maps) != reactant.GetNumHeavyAtoms():
        raise ValueError("Missing or duplicated heavy-atom maps")

    def bonds(mol: Chem.Mol) -> dict[tuple[int, int], float]:
        return {
            tuple(
                sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))
            ): b.GetBondTypeAsDouble()
            for b in mol.GetBonds()
            if b.GetBeginAtom().GetAtomicNum() != 1 and b.GetEndAtom().GetAtomicNum() != 1
        }

    before, after = bonds(reactant), bonds(product)
    added = set(after) - set(before)
    if len(added) != 2 or set(before) - set(after):
        raise ValueError("Not an isolated two-bond cycloaddition")
    endpoints = {x for edge in added for x in edge}
    if len(endpoints) != 4:
        raise ValueError("Cycloaddition endpoints are not distinct")
    role_indices = {}
    expected_changes = set(added)
    for index, frag in enumerate(fragments):
        ends = [maps[x] for x in endpoints if maps[x] in frag]
        if len(ends) != 2:
            raise ValueError("New bonds do not join two independent components")
        # The reactive four-atom path need not be the graph's shortest path:
        # furan and cyclopentadiene have a two-edge bridge between the termini.
        paths = []

        def walk(path: tuple[int, ...], target: int, found: list) -> None:
            if path[-1] == target:
                found.append(path)
                return
            if len(path) == 4:
                return
            for neighbor in reactant.GetAtomWithIdx(path[-1]).GetNeighbors():
                nxt = neighbor.GetIdx()
                if nxt not in path and neighbor.GetAtomicNum() != 1:
                    walk((*path, nxt), target, found)

        walk((ends[0],), ends[1], paths)
        matches = []
        for path in paths:
            path_maps = [reactant.GetAtomWithIdx(i).GetAtomMapNum() for i in path]
            edges = [tuple(sorted(edge)) for edge in zip(path_maps, path_maps[1:], strict=False)]
            old = [before[e] for e in edges]
            new = [after[e] for e in edges]
            if old == [2.0, 1.0, 2.0] and new == [1.0, 2.0, 1.0]:
                matches.append(("diene", edges))
            elif len(old) == 1 and old[0] in (2.0, 3.0) and new[0] == old[0] - 1:
                matches.append(("ene", edges))
        if len(matches) != 1:
            raise ValueError("No unique supported 4+2 bond-order path")
        role, edges = matches[0]
        role_indices[role] = index
        expected_changes.update(edges)
    if set(role_indices) != {"ene", "diene"}:
        raise ValueError("Ambiguous substrate roles")
    actual_changes = {
        edge for edge in set(before) | set(after) if before.get(edge) != after.get(edge)
    }
    if actual_changes != expected_changes:
        raise ValueError("Additional changes outside the 4+2 center")
    parts = Chem.GetMolFrags(reactant, asMols=True)
    return tuple(
        canonical(Chem.MolToSmiles(parts[role_indices[role]])) for role in ("ene", "diene")
    )


def coded_substrate(code: str, role: str) -> str:
    """Decode Mahdian substituents as connectivity only; do not infer E/Z."""
    substituents = {
        "1": "F",
        "2": "C#N",
        "3": "OC",
        "4": "C",
        "5": "C(C)(C)C",
        "6": None,
        "7": "c1ccccc1",
        "8": "C(=O)OC",
        "9": "C=O",
    }
    codes = code.split("_")
    expected = 2 if role == "ene" else 4
    if len(codes) != expected:
        raise ValueError("Unexpected substituent code")
    mol = Chem.RWMol(Chem.MolFromSmiles("C=C" if role == "ene" else "C=CC=C"))
    for position, item in enumerate(codes):
        subst = substituents[item]
        if subst is None:
            continue
        fragment = Chem.MolFromSmiles(subst)
        start = mol.GetNumAtoms()
        mol.InsertMol(fragment)
        mol.AddBond(position, start, Chem.BondType.SINGLE)
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract(source: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    records: list[dict] = []
    errors: list[dict] = []
    counts = Counter()

    def append(dataset: str, row_id: str, ene: str, diene: str, **fields) -> None:
        records.append(
            {
                "dataset": dataset,
                "source_row": row_id,
                "ene_smiles": canonical(ene),
                "diene_smiles": canonical(diene),
                **fields,
            }
        )

    for filename, dataset, doi in (
        ("ferrer-xtb.csv", "ferrer_xtb_no_logs", "10.6084/m9.figshare.29118509.v5"),
        ("ferrer-dft.csv", "ferrer_dft_no_logs", "10.6084/m9.figshare.28768301.v1"),
    ):
        path = source / filename
        if not path.exists():
            continue
        for n, row in enumerate(csv.DictReader(path.open()), 2):
            counts[dataset] += 1
            try:
                ene, diene = da_roles(row.get("reaction") or row["smiles"])
                append(
                    dataset,
                    str(n),
                    ene,
                    diene,
                    evidence="reported_concerted_computation",
                    stereo="source_smiles_preserved",
                    source_doi=doi,
                    source_id=row.get("R", ""),
                    source_pair_id=row.get("ID", ""),
                    activation=row.get("G(TS)", row.get("G(TS)_xtb", "")),
                    reaction_energy=row.get("DrG", row.get("DrG_xtb", "")),
                    energy_units="kcal/mol",
                    source_file=filename,
                )
            except Exception as error:
                errors.append(
                    {
                        "dataset": dataset,
                        "source_row": n,
                        "reason": str(error),
                        "source_id": row.get("R", ""),
                    }
                )

    dataset = "mahdian_2026"
    for n, row in enumerate(csv.DictReader((source / "mahdian.csv").open()), 2):
        counts[dataset] += 1
        try:
            append(
                dataset,
                str(n),
                coded_substrate(row["dienophile"], "ene"),
                coded_substrate(row["diene"], "diene"),
                evidence="reported_concerted_computation",
                stereo="connectivity_only_from_substituent_codes",
                source_doi="10.1021/acs.joc.5c02349",
                source_ene_id=row["dienophile"],
                source_diene_id=row["diene"],
                source_file="mahdian.csv",
            )
        except Exception as error:
            errors.append({"dataset": dataset, "source_row": n, "reason": str(error)})

    dataset = "tetrazine_tco_2026"
    with (source / "tetrazine.csv").open() as handle:
        reader = csv.reader(handle)
        next(reader)
        for n, row in enumerate(reader, 2):
            if not any(row):
                continue
            counts[dataset] += 1
            try:
                conditions = [
                    {"solvent": row[i], "temperature_C": row[i + 1], "k2_source_value": row[i + 2]}
                    for i in (7, 10, 13)
                    if row[i + 2].strip()
                ]
                append(
                    dataset,
                    str(n),
                    row[3],
                    row[4],
                    evidence="pending_mechanism_and_primary_publication",
                    stereo="source_smiles_preserved",
                    source_doi="10.5281/zenodo.18701607",
                    source_id=row[0],
                    source_ene_id=row[1],
                    source_diene_id=row[2],
                    source_file="tetrazine.csv",
                    conditions=conditions,
                )
            except Exception as error:
                errors.append({"dataset": dataset, "source_row": n, "reason": str(error)})

    dataset = "cimtools_da"
    blocks = (source / "cimtools-da.rdf").read_text().split("$RFMT")[1:]
    for n, block in enumerate(blocks, 1):
        counts[dataset] += 1
        try:
            rxnblock, *metadata = block.lstrip("\n").split("$DTYPE", 1)
            rxn = rdChemReactions.ReactionFromRxnBlock(rxnblock, sanitize=True)
            reaction = rdChemReactions.ReactionToSmiles(rxn)
            ene, diene = da_roles(reaction)
            fields = (
                dict(re.findall(r"(.*?)\n\$DATUM (.*?)(?=\n\$DTYPE|\Z)", metadata[0], re.S))
                if metadata
                else {}
            )
            append(
                dataset,
                str(n),
                ene,
                diene,
                evidence="pending_catalyst_and_mechanism_audit",
                stereo="source_molfile_preserved",
                source_doi="10.1134/S0022476617040023",
                source_file="cimtools-da.rdf",
                source_fields={k.strip(): v.strip() for k, v in fields.items()},
            )
        except Exception as error:
            errors.append({"dataset": dataset, "source_row": n, "reason": str(error)})

    # Exact source identity and connectivity identity are intentionally distinct.
    molecules: dict[tuple, dict] = {}
    pair_index = defaultdict(list)
    for row in records:
        ids = {}
        for role in ("ene", "diene"):
            smiles = row[f"{role}_smiles"]
            conn = connectivity(smiles)
            resolution = (
                "connectivity_only"
                if "connectivity_only" in row["stereo"]
                else "source_stereochemistry"
            )
            key = (role, smiles, resolution)
            molecule_id = (
                role + "_" + hashlib.sha256((smiles + "|" + resolution).encode()).hexdigest()[:16]
            )
            ids[role] = molecule_id
            if key not in molecules:
                mol = Chem.MolFromSmiles(smiles)
                molecules[key] = {
                    "molecule_id": molecule_id,
                    "role": role,
                    "smiles": smiles,
                    "connectivity_smiles": conn,
                    "resolution": resolution,
                    "heavy_atoms": mol.GetNumHeavyAtoms(),
                    "elements": sorted({a.GetSymbol() for a in mol.GetAtoms()}),
                    "formal_charge": Chem.GetFormalCharge(mol),
                    "datasets": set(),
                    "evidence": set(),
                }
            molecules[key]["datasets"].add(row["dataset"])
            molecules[key]["evidence"].add(row["evidence"])
        row["ene_id"], row["diene_id"] = ids["ene"], ids["diene"]
        pair_index[(ids["ene"], ids["diene"])].append(
            {
                "dataset": row["dataset"],
                "source_row": row["source_row"],
                "evidence": row["evidence"],
            }
        )
    molecule_rows = []
    for row in molecules.values():
        row["datasets"] = sorted(row["datasets"])
        row["evidence"] = sorted(row["evidence"])
        molecule_rows.append(row)
    dump_jsonl(out / "molecules.jsonl", molecule_rows)
    dump_jsonl(out / "observations.jsonl", records)
    dump_jsonl(
        out / "observed-pairs.jsonl",
        [{"ene_id": e, "diene_id": d, "observations": refs} for (e, d), refs in pair_index.items()],
    )
    dump_jsonl(out / "extraction-exceptions.jsonl", errors)
    summary = {}
    for dataset in counts:
        subset = [r for r in records if r["dataset"] == dataset]
        summary[dataset] = {
            "source_records": counts[dataset],
            "extracted_records": len(subset),
            "ene_source_identities": len({r["ene_id"] for r in subset}),
            "diene_source_identities": len({r["diene_id"] for r in subset}),
            "observed_pairs": len({(r["ene_id"], r["diene_id"]) for r in subset}),
            "unordered_substrate_pairs": len(
                {tuple(sorted((r["ene_smiles"], r["diene_smiles"]))) for r in subset}
            ),
            "ene_connectivities": len({connectivity(r["ene_smiles"]) for r in subset}),
            "diene_connectivities": len({connectivity(r["diene_smiles"]) for r in subset}),
            "evidence": sorted({r["evidence"] for r in subset}),
        }
    reported = [r for r in records if r["evidence"] == "reported_concerted_computation"]
    projected = {(connectivity(r["ene_smiles"]), connectivity(r["diene_smiles"])) for r in reported}
    projected_sources = defaultdict(set)
    for row in reported:
        for role in ("ene", "diene"):
            projected_sources[(role, connectivity(row[f"{role}_smiles"]))].add(row["dataset"])
    projected_rows = []
    for role, position in (("ene", 0), ("diene", 1)):
        with (out / f"reported-connectivity-{role}.smi").open("w") as handle:
            for smiles in sorted({pair[position] for pair in projected}):
                mid = role + "_connectivity_" + hashlib.sha256(smiles.encode()).hexdigest()[:16]
                handle.write(f"{smiles}\t{mid}\n")
                projected_rows.append(
                    {
                        "molecule_id": mid,
                        "role": role,
                        "connectivity_smiles": smiles,
                        "datasets": sorted(projected_sources[(role, smiles)]),
                    }
                )
    dump_jsonl(out / "reported-connectivity-molecules.jsonl", projected_rows)
    dump_jsonl(
        out / "reported-connectivity-pairs.jsonl",
        [
            {"ene_connectivity_smiles": ene, "diene_connectivity_smiles": diene}
            for ene, diene in sorted(projected)
        ],
    )
    summary["reported_connectivity_union"] = {
        "source_observations": len(reported),
        "ene_connectivities": len({e for e, _ in projected}),
        "diene_connectivities": len({d for _, d in projected}),
        "role_specific_observed_pairs": len(projected),
        "unordered_substrate_pairs": len({tuple(sorted(pair)) for pair in projected}),
        "interpretation": "Public source-reported concerted computational snapshots; "
        "not independently IRC-verified and not the complete literature.",
    }
    for role in ("ene", "diene"):
        for label, predicate in (
            ("reported", lambda r: "reported_concerted_computation" in r["evidence"]),
            ("pending", lambda r: "reported_concerted_computation" not in r["evidence"]),
        ):
            with (out / f"{label}-{role}.smi").open("w") as handle:
                for row in molecule_rows:
                    if row["role"] == role and predicate(row):
                        handle.write(f"{row['smiles']}\t{row['molecule_id']}\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.iterdir()
        if path.is_file() and path.suffix in (".csv", ".rdf", ".json", ".txt", ".xml", ".pdf")
    }
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "rdkit_version": rdBase.rdkitVersion,
                "source_directory": str(source.resolve()),
                "source_sha256": hashes,
                "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "identity_policy": "Preserve source stereo, charge and isotope; remove atom maps/H.",
                "mechanism_policy": "Topology alone does not establish concertedness.",
                "cartesian_completion": False,
            },
            indent=2,
        )
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()
